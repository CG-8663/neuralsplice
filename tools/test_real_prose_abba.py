import io
import json
import unittest
from unittest.mock import patch

import real_prose_abba as abba


class CompletionEvidence(unittest.TestCase):
    def test_missing_or_empty_text_is_not_a_successful_sample(self):
        for choice in ({"message": {"content": "hello"}}, {"text": ""}, {"text": "hello"}):
            body = {"choices": [choice], "usage": {"completion_tokens": 2}}
            with self.subTest(choice=choice), patch.object(
                abba.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(body).encode())
            ):
                result = abba.run_arm("test", "http://localhost", [
                    {"id": 1, "prompt": "Greet me", "max_tokens": 2}
                ], 1)
                stats = abba.arm_stats(result)
                self.assertEqual(stats["errors"], 0 if choice.get("text") else 1)
                self.assertEqual(stats["gen_tokens"], 2 if choice.get("text") else 0)
                self.assertEqual(stats["tokens_estimated"], 0)

    def test_estimated_tokens_are_flagged_not_silent(self):
        body = {"choices": [{"text": "hello"}], "usage": {}}
        with patch.object(
            abba.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(body).encode())
        ):
            result = abba.run_arm("test", "http://localhost", [
                {"id": 1, "prompt": "Greet me", "max_tokens": 2}
            ], 1)
            stats = abba.arm_stats(result)
            self.assertEqual(stats["tokens_estimated"], 1)
            self.assertGreater(stats["gen_tokens"], 0)
