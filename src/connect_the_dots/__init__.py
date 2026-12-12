"""Connect the Dots — Find connections that keyword search misses."""

from .abstract_loaders import (
    load_abstract_batch,
    load_abstracts,
    load_arxiv_atom,
    load_arxiv_json,
    load_pubmed_json,
)

__version__ = "1.0.0"
SKILL_NAME = "connect-the-dots"
ALIAS = "dots"

__all__ = [
    "ALIAS",
    "SKILL_NAME",
    "__version__",
    "load_abstract_batch",
    "load_abstracts",
    "load_arxiv_atom",
    "load_arxiv_json",
    "load_pubmed_json",
]
