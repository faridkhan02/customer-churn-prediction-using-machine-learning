import os
import subprocess
import sys

import pytest

from src import config
from src.uploads import read_table


def test_public_demo_disables_external_drafts():
    env = dict(os.environ, PUBLIC_DEMO="true", ENABLE_GENAI="true", GROQ_API_KEY="fake")
    subprocess.run([sys.executable, "-c",
                    "from src import config; assert config.PUBLIC_DEMO and not config.ENABLE_GENAI"],
                   check=True, env=env)


@pytest.mark.parametrize("data,limit", [
    (b"amount\n" + b"x" * (2 * 1024 * 1024), "2 MB"),
    (b"a," * 64 + b"a\n", "64 columns"),
    (b"amount\n" + b"1\n" * 10001, "10,000 rows"),
])
def test_public_demo_limits(monkeypatch, data, limit):
    monkeypatch.setattr(config, "PUBLIC_DEMO", True)
    with pytest.raises(ValueError, match=limit):
        read_table(data)
    assert len(read_table(b"amount\n1\n")) == 1
