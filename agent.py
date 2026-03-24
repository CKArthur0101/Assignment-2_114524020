\
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from tools import SearchTool, calculate_expression

load_dotenv()


SYSTEM_PROMPT = """You are a general-purpose Python ReAct Agent.

Your job is to solve user questions by thinking step by step and using tools when needed.

You must follow this exact pattern:

Thought: reason about what to do next
Action: Search["your search query here"]

OR

Thought: reason about what to compute next
Action: Calculate["your arithmetic expression here"]

When you have enough evidence, finish with:
Thought: I now have enough information.
Final Answer: <your concise answer>

Rules:
1. Never invent an Observation. Observations only come from tools.
2. Use Search for factual or current information.
3. Use Calculate only for arithmetic.
4. If a search result is empty, weak, or off-topic, reflect and try a better query.
5. Be concise, but show useful reasoning steps.
6. Prefer task decomposition for multi-step problems.
7. Do not use markdown bullet lists inside Thought.
8. Output exactly one Thought and at most one Action per turn, unless you are giving Final Answer.
9. If the question asks for comparison, retrieve concrete specs before answering.
10. For population fraction questions, first gather both numbers, then calculate.

Few-shot example:

User: What fraction of Germany's population is Austria's population?
Assistant:
Thought: I need the latest populations for Germany and Austria before calculating the fraction.
Action: Search["Germany current population"]

Observation: [1] Germany population data ...
Assistant:
Thought: I found Germany's population. Now I need Austria's population.
Action: Search["Austria current population"]

Observation: [1] Austria population data ...
Assistant:
Thought: I now have both population values, so I should divide Austria by Germany.
Action: Calculate["9200000 / 84000000"]

Observation: 0.10952380952380952
Assistant:
Thought: I now have enough information.
Final Answer: Austria's population is about 0.11 of Germany's population, or about 10.95%.

Another example of reflection:

User: Who is the CEO of the startup Morphic AI search?
Assistant:
Thought: I should search directly for the company's CEO first.
Action: Search["Morphic AI search CEO"]

Observation: No results found.
Assistant:
Thought: The first query was too narrow. I should try related terms like founders or the company about page.
Action: Search["Morphic AI founders"]

Observation: [1] Morphic official site ...
Assistant:
Thought: I now have enough information.
Final Answer: Based on the search results, <answer with source-backed conclusion>.
"""


@dataclass
class StepRecord:
    iteration: int
    assistant_output: str
    observation: Optional[str] = None


@dataclass
class RunTrace:
    query: str
    final_answer: str = ""
    steps: List[StepRecord] = field(default_factory=list)

    def to_pretty_text(self) -> str:
        lines = [f"USER QUESTION: {self.query}", ""]
        for step in self.steps:
            lines.append(f"--- Iteration {step.iteration} ---")
            lines.append(step.assistant_output.rstrip())
            if step.observation is not None:
                lines.append(f"Observation: {step.observation}")
            lines.append("")
        lines.append(f"FINAL ANSWER: {self.final_answer}")
        return "\n".join(lines).strip() + "\n"


class ReActAgent:
    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int | None = None,
        temperature: float | None = None,
    ) -> None:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing. Please add it to your .env file.")

        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        self.max_steps = max_steps if max_steps is not None else int(os.getenv("MAX_STEPS", "5"))
        self.temperature = (
            temperature if temperature is not None else float(os.getenv("TEMPERATURE", "0"))
        )

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.system_prompt = system_prompt
        self.search_tool = SearchTool()
        self.session_runs: List[RunTrace] = []

    def execute(self, query: str) -> RunTrace:
        """
        Run one full ReAct loop for a single question.
        The *same object* can be reused across multiple queries.
        """
        working_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": query},
        ]
        trace = RunTrace(query=query)

        for iteration in range(1, self.max_steps + 1):
            assistant_output = self._call_llm(working_messages).strip()
            step = StepRecord(iteration=iteration, assistant_output=assistant_output)
            trace.steps.append(step)

            final_answer = self._extract_final_answer(assistant_output)
            if final_answer is not None:
                trace.final_answer = final_answer
                self.session_runs.append(trace)
                return trace

            action = self._extract_action(assistant_output)
            if action is None:
                trace.final_answer = (
                    "The agent stopped because it did not produce a valid Action or Final Answer."
                )
                self.session_runs.append(trace)
                return trace

            action_name, action_arg = action
            if action_name == "search":
                observation = self.search_tool.search(action_arg)
            elif action_name == "calculate":
                observation = calculate_expression(action_arg)
            else:
                observation = f"Unsupported action: {action_name}"

            step.observation = observation

            working_messages.append({"role": "assistant", "content": assistant_output})
            working_messages.append({"role": "user", "content": f"Observation: {observation}"})

        trace.final_answer = "Max iterations reached before a Final Answer was produced."
        self.session_runs.append(trace)
        return trace

    def _call_llm(self, messages: List[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            stop=["\nObservation:"],
        )
        return response.choices[0].message.content or ""

    @staticmethod
    def _extract_final_answer(text: str) -> Optional[str]:
        match = re.search(r"Final Answer:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def _extract_action(text: str) -> Optional[tuple[str, str]]:
        match = re.search(r'Action:\s*([A-Za-z_]+)\["(.*)"\]\s*$', text.strip(), flags=re.DOTALL)
        if not match:
            return None
        action_name = match.group(1).strip().lower()
        action_arg = match.group(2).strip()
        return action_name, action_arg
