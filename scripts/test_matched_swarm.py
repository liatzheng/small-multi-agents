import io
import json
import unittest
from unittest.mock import patch

import plot_swarm_scaling_ratios as figures
import run_swarm as transport
import run_swarm_scaling as swarm


class MatchedSwarmTest(unittest.TestCase):
    def test_corpus_and_sources_are_checkout_relative(self):
        self.assertEqual(len(swarm.load_corpus()), 100)
        for name in swarm.source_hashes():
            self.assertTrue((swarm.HERE / name).is_file())
            self.assertNotIn(str(swarm.HERE), name)
        self.assertEqual(figures.RUNS, swarm.HERE / "results" / swarm.RUN_NAME)

    def test_stream_keeps_provider_usage_and_http_timers(self):
        chunk = dict(model="qwen/qwen3-14b", provider="DeepInfra",
                     usage=dict(prompt_tokens=12, completion_tokens=2),
                     choices=[dict(delta=dict(content="(42)"), finish_reason="stop")])
        stream = ("data: " + json.dumps(chunk) + "\ndata: [DONE]\n").encode()
        with patch.object(transport.urllib.request, "urlopen", return_value=io.BytesIO(stream)):
            data, _ = transport.read_stream(object(), deadline_seconds=60)
        self.assertEqual(data["served_model"], chunk["model"])
        self.assertEqual(data["provider"], chunk["provider"])
        self.assertEqual(data["usage"], chunk["usage"])
        self.assertEqual(data["choices"][0]["message"]["content"], "(42)")
        self.assertGreaterEqual(data["http_stream_seconds"], data["http_first_token_seconds"])


if __name__ == "__main__":
    unittest.main()
