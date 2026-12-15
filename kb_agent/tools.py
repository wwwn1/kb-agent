"""Week 3 工具：知识库检索、计算器、SQLite 只读查询。"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .db import DEFAULT_DB_PATH, ensure_database
from .rag import RagPipeline

MAX_OBSERVATION_CHARS = 4000
MAX_SQL_ROWS = 50
SQL_TIMEOUT_SECONDS = 5.0

ALLOWED_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
ALLOWED_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
CALC_CONSTANTS = {"pi": math.pi, "e": math.e}
CALC_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|ANALYZE|TRUNCATE)\b",
    re.I,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]


def _format_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("指数过大")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("除数不能为 0")
        result = ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(result, complex) or not math.isfinite(result):
            raise ValueError("计算结果不是有限实数")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY:
        return ALLOWED_UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name) and node.id in CALC_CONSTANTS:
        return CALC_CONSTANTS[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in CALC_FUNCTIONS
        and not node.keywords
    ):
        args = [_eval_node(argument) for argument in node.args]
        if len(args) > 2:
            raise ValueError("函数参数过多")
        result = CALC_FUNCTIONS[node.func.id](*args)
        if isinstance(result, complex) or not math.isfinite(result):
            raise ValueError("计算结果不是有限实数")
        return result
    raise ValueError("不支持的表达式，只允许四则运算、幂运算和基础数学函数")


def safe_calculate(expression: str) -> str:
    expression = expression.strip()
    if not expression:
        raise ValueError("expression 不能为空")
    if len(expression) > 200:
        raise ValueError("表达式过长")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误：{exc.msg}") from exc
    value = _eval_node(tree)
    return _format_number(value)


def _validate_sql(sql: str) -> str:
    sql = sql.strip()
    if not sql:
        raise ValueError("sql 不能为空")
    if len(sql) > 2000:
        raise ValueError("SQL 过长")
    body = sql.rstrip(";").strip()
    if ";" in body:
        raise ValueError("一次只能执行一条 SQL 语句")
    if not re.match(r"^(SELECT|WITH)\b", body, re.I):
        raise ValueError("只允许 SELECT / WITH 只读查询")
    if FORBIDDEN_SQL.search(body):
        raise ValueError("只允许只读查询，禁止写操作")
    return body


class Toolkit:
    def __init__(
        self,
        pipeline: RagPipeline,
        db_path: Path | None = None,
        docs_dir: Path | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.db_path = ensure_database(
            docs_dir or pipeline.docs_dir, db_path or DEFAULT_DB_PATH
        )
        self.tools: dict[str, ToolSpec] = {}
        self._register_defaults()

    def _register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def _register_defaults(self) -> None:
        self._register(
            ToolSpec(
                name="search_knowledge_base",
                description=(
                    "检索本地知识库笔记，返回最相关的文档片段（含来源文件、章节标题和正文）。"
                    "适合回答概念、步骤、方法、注意事项等问题。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "要检索的问题或关键词",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "返回片段数量，1-5，默认 3",
                            "minimum": 1,
                            "maximum": 5,
                        },
                    },
                    "required": ["query"],
                },
                handler=self._search_knowledge_base,
            )
        )
        self._register(
            ToolSpec(
                name="calculator",
                description=(
                    "计算数学表达式，支持 + - * / // % **、括号，以及 sqrt/log/log10/sin/cos/tan/abs/round 和常量 pi/e。"
                    "只用于数值计算，不执行代码。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "数学表达式，例如 (1067-354)/1067*100",
                        }
                    },
                    "required": ["expression"],
                },
                handler=self._calculator,
            )
        )
        self._register(
            ToolSpec(
                name="query_database",
                description=(
                    "对本地 SQLite 数据库执行只读 SQL 查询（只允许 SELECT / WITH）。"
                    "表结构：\n"
                    "- notes(id, filename, title, char_count, section_count)\n"
                    "- sections(id, note_id, seq, heading, char_count)\n"
                    "char_count 为非空白字符数（含 Markdown 标记），section_count 为二级标题数量。"
                    "示例：SELECT title, char_count FROM notes ORDER BY char_count DESC LIMIT 3;"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": "一条只读 SQL 查询，例如 SELECT count(*) FROM notes",
                        }
                    },
                    "required": ["sql"],
                },
                handler=self._query_database,
            )
        )

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    def _search_knowledge_base(self, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ValueError("query 不能为空")
        try:
            top_k = int(arguments.get("top_k", 3))
        except (TypeError, ValueError):
            top_k = 3
        top_k = max(1, min(top_k, 5))

        results = self.pipeline.retrieve(query, top_k)
        if not results:
            return "没有检索到相关内容。"
        blocks = []
        for index, result in enumerate(results, 1):
            chunk = result.chunk
            blocks.append(
                f"[{index}] {chunk.source} > {chunk.heading} (score={result.score:.3f})\n{chunk.text}"
            )
        return "\n\n".join(blocks)

    def _calculator(self, arguments: dict[str, Any]) -> str:
        expression = str(arguments.get("expression", "")).strip()
        result = safe_calculate(expression)
        return f"{expression} = {result}"

    def _query_database(self, arguments: dict[str, Any]) -> str:
        sql = _validate_sql(str(arguments.get("sql", "")))
        deadline = time.monotonic() + SQL_TIMEOUT_SECONDS

        def progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            connection.set_progress_handler(progress_handler, 10000)
            cursor = connection.execute(sql)
            if cursor.description is None:
                return json.dumps({"columns": [], "rows": [], "row_count": 0})
            columns = [item[0] for item in cursor.description]
            rows = cursor.fetchmany(MAX_SQL_ROWS + 1)
            truncated = len(rows) > MAX_SQL_ROWS
            rows = rows[:MAX_SQL_ROWS]
            payload = {
                "columns": columns,
                "rows": [list(row) for row in rows],
                "row_count": len(rows),
                "truncated": truncated,
            }
            return json.dumps(payload, ensure_ascii=False, default=str)
        except sqlite3.OperationalError as exc:
            raise ValueError(f"SQL 执行失败：{exc}") from exc
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self.tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any] | str) -> tuple[str, bool]:
        """执行工具，返回 (observation, is_error)。任何异常都转成可读 observation。"""
        spec = self.tools.get(name)
        if spec is None:
            return f"错误：未知工具 {name}。可用工具：{', '.join(self.tools)}", True

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return f"错误：工具参数不是合法 JSON（{exc}）", True
        if not isinstance(arguments, dict):
            return "错误：工具参数必须是 JSON 对象", True

        try:
            observation = spec.handler(arguments)
            if not isinstance(observation, str):
                observation = json.dumps(observation, ensure_ascii=False, default=str)
            if len(observation) > MAX_OBSERVATION_CHARS:
                observation = observation[:MAX_OBSERVATION_CHARS] + "\n...[结果过长已截断]"
            return observation, False
        except Exception as exc:  # noqa: BLE001 - 工具错误要回传给模型
            return f"错误：{type(exc).__name__}: {exc}", True
