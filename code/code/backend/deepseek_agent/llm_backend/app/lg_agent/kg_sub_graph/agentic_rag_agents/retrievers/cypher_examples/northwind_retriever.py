from pathlib import Path
import re

from pydantic import Field
import yaml

from app.lg_agent.kg_sub_graph.agentic_rag_agents.retrievers.cypher_examples.base import (
    BaseCypherExampleRetriever,
)


class NorthwindCypherRetriever(BaseCypherExampleRetriever):
    """
    从显式样例文件中读取 Cypher few-shot 示例。

    面试展示时，这样比把示例硬编码在运行时代码里更透明；
    如果样例资源缺失，则直接报错，而不是静默退回内置示例。
    """

    examples_path: Path = Field(
        default=Path(__file__).with_name("northwind_examples.yaml")
    )

    def _load_examples(self) -> list[dict[str, str]]:
        path = self.examples_path
        if not path.exists():
            raise FileNotFoundError(f"Cypher 示例文件不存在: {path}")

        with path.open("r", encoding="utf-8") as file:
            payload = yaml.safe_load(file) or {}

        raw_examples = payload.get("queries")
        if not isinstance(raw_examples, list) or not raw_examples:
            raise ValueError(f"Cypher 示例文件为空或格式不正确: {path}")

        examples: list[dict[str, str]] = []
        for item in raw_examples:
            if not isinstance(item, dict):
                continue

            question = item.get("question")
            cypher = item.get("cypher") or item.get("cql")
            category = item.get("category", "")
            if not question or not cypher:
                continue

            examples.append(
                {
                    "question": str(question),
                    "cypher": str(cypher),
                    "category": str(category),
                }
            )

        if not examples:
            raise ValueError(f"Cypher 示例文件中没有可用示例: {path}")

        return examples

    def get_examples(self, query: str, k: int = 5) -> str:
        """
        根据用户查询返回相关的 Cypher 查询示例。
        """
        examples = self._load_examples()

        def compute_relevance(example: dict[str, str], current_query: str) -> int:
            score = 0
            query_words = set(re.findall(r"\w+", current_query.lower()))
            example_words = set(re.findall(r"\w+", example["question"].lower()))

            overlap = len(query_words.intersection(example_words))
            if overlap > 0:
                score += overlap * 2

            important_patterns = [
                (r"产品|商品", "产品"),
                (r"类别|分类", "类别"),
                (r"供应商", "供应商"),
                (r"订单", "订单"),
                (r"客户", "客户"),
                (r"员工", "员工"),
                (r"物流|配送", "物流"),
                (r"评价|评论", "评价"),
                (r"手册|说明书", "手册"),
            ]

            for pattern, category in important_patterns:
                if re.search(pattern, current_query):
                    if re.search(pattern, example["question"]):
                        score += 3
                    if category in example.get("category", ""):
                        score += 2

            return score

        scored_examples = [
            (example, compute_relevance(example, query)) for example in examples
        ]
        scored_examples.sort(key=lambda item: item[1], reverse=True)

        selected_examples = [example for example, _ in scored_examples[:k]]
        return "\n\n".join(
            [
                f"Question: {example['question']}\nCypher: {example['cypher']}"
                for example in selected_examples
            ]
        )
