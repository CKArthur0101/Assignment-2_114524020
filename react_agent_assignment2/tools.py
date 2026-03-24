\
from __future__ import annotations

import ast
import math
import os
from dataclasses import dataclass
from typing import List

import requests
from duckduckgo_search import DDGS


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchTool:
    """
    A small provider-agnostic search wrapper.
    Supported providers:
    - tavily
    - serper
    - ddg
    """

    def __init__(self, provider: str | None = None, timeout: int = 20) -> None:
        self.provider = (provider or os.getenv("SEARCH_PROVIDER", "tavily")).strip().lower()
        self.timeout = timeout

    def search(self, query: str, max_results: int = 5) -> str:
        try:
            if self.provider == "tavily":
                return self._search_tavily(query, max_results=max_results)
            if self.provider == "serper":
                return self._search_serper(query, max_results=max_results)
            if self.provider == "ddg":
                return self._search_ddg(query, max_results=max_results)
            return f"Search provider error: unsupported provider '{self.provider}'."
        except Exception as exc:  # noqa: BLE001
            return f"Search error: {type(exc).__name__}: {exc}"

    def _search_tavily(self, query: str, max_results: int = 5) -> str:
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            return "Search error: TAVILY_API_KEY is missing."

        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results", [])
        if not results:
            return "No results found."

        normalized: List[SearchResult] = []
        for item in results[:max_results]:
            normalized.append(
                SearchResult(
                    title=item.get("title", "(no title)"),
                    url=item.get("url", ""),
                    snippet=(item.get("content") or item.get("snippet") or "").strip(),
                )
            )
        return self._format_results(normalized)

    def _search_serper(self, query: str, max_results: int = 5) -> str:
        api_key = os.getenv("SERPER_API_KEY", "").strip()
        if not api_key:
            return "Search error: SERPER_API_KEY is missing."

        response = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        organic = payload.get("organic", [])
        if not organic:
            return "No results found."

        normalized: List[SearchResult] = []
        for item in organic[:max_results]:
            normalized.append(
                SearchResult(
                    title=item.get("title", "(no title)"),
                    url=item.get("link", ""),
                    snippet=(item.get("snippet") or "").strip(),
                )
            )
        return self._format_results(normalized)

    def _search_ddg(self, query: str, max_results: int = 5) -> str:
        results = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    SearchResult(
                        title=item.get("title", "(no title)"),
                        url=item.get("href", ""),
                        snippet=(item.get("body") or "").strip(),
                    )
                )

        if not results:
            return "No results found."
        return self._format_results(results[:max_results])

    @staticmethod
    def _format_results(results: List[SearchResult]) -> str:
        lines = []
        for idx, item in enumerate(results, start=1):
            lines.append(f"[{idx}] {item.title}")
            if item.url:
                lines.append(f"URL: {item.url}")
            if item.snippet:
                lines.append(f"Snippet: {item.snippet}")
            lines.append("")
        return "\n".join(lines).strip()


def calculate_expression(expression: str) -> str:
    """
    A safe arithmetic helper for simple calculations.
    Allowed:
    - numbers
    - + - * / ** % // parentheses
    - a few math functions/constants
    """
    allowed_names = {
        "pi": math.pi,
        "e": math.e,
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "abs": abs,
        "round": round,
    }

    try:
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in allowed_names:
                    return "Calculation error: unsupported function."
            elif isinstance(node, ast.Name):
                if node.id not in allowed_names:
                    return f"Calculation error: unknown name '{node.id}'."
            elif not isinstance(
                node,
                (
                    ast.Expression,
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.Constant,
                    ast.Load,
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.Pow,
                    ast.Mod,
                    ast.FloorDiv,
                    ast.USub,
                    ast.UAdd,
                    ast.Call,
                    ast.Name,
                    ast.Tuple,
                ),
            ):
                return f"Calculation error: unsupported syntax '{type(node).__name__}'."

        value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, allowed_names)
        return str(value)
    except Exception as exc:  # noqa: BLE001
        return f"Calculation error: {type(exc).__name__}: {exc}"
