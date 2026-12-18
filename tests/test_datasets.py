import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class DatasetIntegrityTests(unittest.TestCase):
    def test_minilm_dataset_counts_schema_and_no_duplicates(self):
        jsonl_rows = [
            json.loads(line)
            for line in (REPO_ROOT / "miniLM-L6" / "dataset.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        json_rows = json.loads(
            (REPO_ROOT / "miniLM-L6" / "dataset.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(jsonl_rows), 400)
        self.assertEqual(jsonl_rows, json_rows)
        self.assertEqual(len({r["text"] for r in jsonl_rows}), 400)
        self.assertEqual(
            dict(Counter(r["label"] for r in jsonl_rows)),
            {
                "casual": 80,
                "productivity": 80,
                "system": 80,
                "research": 80,
                "communication": 80,
            },
        )

    def test_functiongemma_dataset_counts_tools_and_no_duplicates(self):
        orig = [
            json.loads(line)
            for line in (REPO_ROOT / "FunctionGemma" / "functiongemma_dataset_original.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        canon = [
            json.loads(line)
            for line in (REPO_ROOT / "FunctionGemma" / "functiongemma_dataset.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(orig), 520)
        self.assertEqual(len(canon), 520)

        queries = []
        tools = []
        for row in canon:
            msgs = row["messages"]
            self.assertEqual([m["role"] for m in msgs], ["developer", "user", "assistant"])
            queries.append(msgs[1]["content"])
            tools.append(json.loads(msgs[2]["content"])["tool"])

        self.assertEqual(len(set(queries)), 520)
        counts = Counter(tools)
        self.assertEqual(len(counts), 13)
        self.assertTrue(all(v == 40 for v in counts.values()), counts)

    def test_qwen_and_bge_datasets_have_expected_schemas_and_no_duplicates(self):
        qwen_rows = [
            json.loads(line)
            for line in (REPO_ROOT / "qwen-0.5b-lora" / "dataset.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(qwen_rows), 104)
        self.assertEqual(
            len({(r["instruction"], r["response"]) for r in qwen_rows}),
            104,
        )

        passages = json.loads(
            (REPO_ROOT / "bge-rag" / "passages.json").read_text(encoding="utf-8")
        )
        qa_pairs = json.loads(
            (REPO_ROOT / "bge-rag" / "qa_pairs.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(passages), 6)
        self.assertEqual(len(qa_pairs), 14)
        passage_ids = {p["id"] for p in passages}
        self.assertEqual(len(passage_ids), 6)
        self.assertEqual(len({q["question"] for q in qa_pairs}), 14)
        for pair in qa_pairs:
            self.assertIn(pair["positive_passage_id"], passage_ids)

    def test_llama_context_grouped_split_has_zero_train_eval_overlap(self):
        raw = [
            json.loads(line)
            for line in (REPO_ROOT / "llama-3.2-3B" / "dataset" / "combined_dataset.json")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(raw), 3512)
        filtered = [r for r in raw if (r.get("Response") or "").strip()]
        self.assertEqual(len(filtered), 3508)

        random.seed(42)
        groups = defaultdict(list)
        for row in filtered:
            groups[row["Context"]].append(row)
        contexts = list(groups.keys())
        self.assertEqual(len(contexts), 995)
        random.shuffle(contexts)
        split_idx = int(len(contexts) * 0.9)
        train_ctx = set(contexts[:split_idx])
        eval_ctx = set(contexts[split_idx:])
        self.assertEqual(train_ctx & eval_ctx, set())

        train_pairs = {
            (r["Context"], r["Response"]) for r in filtered if r["Context"] in train_ctx
        }
        eval_pairs = {
            (r["Context"], r["Response"]) for r in filtered if r["Context"] in eval_ctx
        }
        self.assertEqual(train_pairs & eval_pairs, set())

    def test_all_local_generators_reproduce_committed_files_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp) / "ft"
            shutil.copytree(
                REPO_ROOT,
                tmp_root,
                ignore=shutil.ignore_patterns(".git", "__pycache__"),
            )
            cases = [
                ("miniLM-L6", [["python3", "generate_dataset.py"]], ["dataset.json", "dataset.jsonl"]),
                ("bge-rag", [["python3", "generate_dataset.py"]], ["passages.json", "qa_pairs.json"]),
                (
                    "FunctionGemma",
                    [["python3", "generate_dataset.py"], ["python3", "fix_dataset.py"]],
                    ["functiongemma_dataset_original.jsonl", "functiongemma_dataset.jsonl"],
                ),
                ("qwen-0.5b-lora", [["python3", "generate_dataset.py"]], ["dataset.jsonl"]),
            ]
            env = dict(os.environ, PYTHONHASHSEED="7")
            for folder, cmds, outputs in cases:
                for cmd in cmds:
                    subprocess.run(
                        cmd,
                        cwd=tmp_root / folder,
                        env=env,
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                for out in outputs:
                    self.assertEqual(
                        (tmp_root / folder / out).read_bytes(),
                        (REPO_ROOT / folder / out).read_bytes(),
                        f"{folder}/{out} drifted",
                    )


if __name__ == "__main__":
    unittest.main()
