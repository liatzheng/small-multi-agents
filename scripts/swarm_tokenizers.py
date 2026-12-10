from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

ASSETS = {
    "qwen": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "gemma3": ("unsloth/gemma-3-4b-it", "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"),
    "26b": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    "31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
}


def asset(family, filename):
    from huggingface_hub import hf_hub_download

    repo, revision = ASSETS[family]
    return Path(hf_hub_download(repo_id=repo, revision=revision, filename=filename))


def invalid_template(message):
    raise ValueError(message)


def load_template(family):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = invalid_template
    return env.from_string(asset(family, "chat_template.jinja").read_text(encoding="utf-8"))
