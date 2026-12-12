"""Tests for PubMed and arXiv abstract batch adapters."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from connect_the_dots.abstract_loaders import (  # noqa: E402
    infer_domain,
    load_abstract_batch,
    load_arxiv_atom,
    load_arxiv_json,
    load_pubmed_json,
)
from connect_the_dots.engine import run_pipeline  # noqa: E402
from connect_the_dots.models import PaperRecord  # noqa: E402


PUBMED_EUTILS_JSON = {
    "PubmedArticleSet": {
        "PubmedArticle": [
            {
                "MedlineCitation": {
                    "PMID": {"#text": "12345678", "Version": "1"},
                    "Article": {
                        "Journal": {
                            "Title": "Cancer Research",
                            "JournalIssue": {"PubDate": {"Year": "2019", "Month": "Nov"}},
                        },
                        "ArticleTitle": "Clinical <i>cancer</i> genes and therapy",
                        "Abstract": {
                            "AbstractText": [
                                {"Label": "BACKGROUND", "#text": "Patients with cancer had elevated markers."},
                                {"Label": "RESULTS", "#text": "Gene therapy improved survival."},
                            ]
                        },
                        "AuthorList": {
                            "Author": [
                                {"ForeName": "Jane", "LastName": "Doe"},
                                {"ForeName": "John", "Initials": "J", "LastName": "Smith"},
                                {"CollectiveName": "Genomics Study Group"},
                            ]
                        },
                    },
                    "MeshHeadingList": {"MeshHeading": [{"DescriptorName": {"#text": "Neoplasms"}}]},
                },
                "PubmedData": {
                    "ArticleIdList": [
                        {"IdType": "pubmed", "Value": "12345678"},
                        {"IdType": "doi", "Value": "10.1000/pubmed-example"},
                        {"IdType": "pmc", "Value": "PMC1234567"},
                    ]
                },
            }
        ]
    }
}

PUBMED_ESUMMARY_JSON = {
    "header": {"type": "esummary", "version": "0.3"},
    "result": {
        "uids": ["31495931"],
        "31495931": {
            "uid": "31495931",
            "pubdate": "2019 Nov",
            "epubdate": "2019 Oct 1",
            "source": "Med Phys",
            "authors": [{"name": "Sarkar B"}],
            "title": "Technical Note: Clinical assessment",
            "pubtype": ["Journal Article"],
            "fulljournalname": "Medical physics",
            "articleids": [
                {"idtype": "pubmed", "value": "31495931"},
                {"idtype": "doi", "value": "10.1002/mp.13810"},
            ],
            "sortpubdate": "2019/11/01 00:00",
        },
    },
}

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>arXiv Query</title>
  <updated>2024-02-01T00:00:00Z</updated>
  <entry>
    <id>http://arxiv.org/abs/2401.12345v2</id>
    <title>
      Deep Learning   for   Language Models
    </title>
    <updated>2024-02-01T00:00:00Z</updated>
    <published>2024-01-15T00:00:00Z</published>
    <summary>
      We study natural language processing. 1D-&gt;2D.
    </summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Smith</name></author>
    <link href="http://arxiv.org/abs/2401.12345v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.12345v2" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.CL"/>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
    <arxiv:doi>10.1000/arxiv-example</arxiv:doi>
    <arxiv:journal_ref>Proceedings of Example 2024</arxiv:journal_ref>
  </entry>
</feed>
"""

ARXIV_JSON = {
    "entries": [
        {
            "id": "http://arxiv.org/abs/2401.54321v1",
            "title": "  Machine Learning   for   Consensus  ",
            "summary": "We prove consensus bounds for distributed systems.",
            "published": "2024-03-01T00:00:00Z",
            "updated": "2024-03-02T00:00:00Z",
            "authors": [{"name": "Alice Example"}, {"name": "Bob Example"}],
            "categories": ["cs.DC", "cs.LG"],
            "primary_category": {"term": "cs.DC"},
            "doi": "10.1000/arxiv-json",
            "pdf_url": "http://arxiv.org/pdf/2401.54321v1",
        }
    ]
}


class TestAbstractLoaders(unittest.TestCase):
    def test_pubmed_eutils_json_normalizes_fields_domain_and_provenance(self) -> None:
        records = load_pubmed_json(PUBMED_EUTILS_JSON)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertIsInstance(rec, PaperRecord)
        self.assertEqual(rec.paper_id, "12345678")
        self.assertEqual(rec.title, "Clinical cancer genes and therapy")
        self.assertEqual(rec.domain, "Biomedicine")
        self.assertEqual(rec.year, 2019)
        self.assertEqual(rec.authors, ("Jane Doe", "John Smith", "Genomics Study Group"))
        self.assertEqual(rec.abstract, "BACKGROUND: Patients with cancer had elevated markers. RESULTS: Gene therapy improved survival.")
        self.assertIn("Neoplasms", rec.concepts)
        provenance = rec.provenance
        self.assertEqual(provenance["source"], "pubmed")
        self.assertEqual(provenance["source_format"], "pubmed-eutils-json")
        self.assertEqual(provenance["source_id"], "12345678")
        self.assertEqual(provenance["pmid"], "12345678")
        self.assertEqual(provenance["doi"], "10.1000/pubmed-example")
        self.assertEqual(provenance["journal"], "Cancer Research")
        self.assertEqual(provenance["source_url"], "https://pubmed.ncbi.nlm.nih.gov/12345678/")
        self.assertEqual(provenance["mesh_terms"], ["Neoplasms"])
        self.assertTrue(provenance["domain_rule"].startswith("keyword:"))
        json.dumps(rec.to_dict(), sort_keys=True)

    def test_pubmed_esummary_json_without_abstract_still_normalizes_metadata(self) -> None:
        rec = load_pubmed_json(PUBMED_ESUMMARY_JSON)[0]
        self.assertEqual(rec.paper_id, "31495931")
        self.assertEqual(rec.title, "Technical Note: Clinical assessment")
        self.assertEqual(rec.abstract, "")
        self.assertEqual(rec.year, 2019)
        self.assertEqual(rec.authors, ("Sarkar B",))
        self.assertEqual(rec.domain, "Biomedicine")
        self.assertEqual(rec.provenance["doi"], "10.1002/mp.13810")
        self.assertEqual(rec.provenance["journal"], "Medical physics")
        self.assertEqual(rec.provenance["published"], "2019 Nov")
        self.assertEqual(rec.provenance["publication_types"], ["Journal Article"])

    def test_pubmed_json_accepts_raw_json_and_file_paths(self) -> None:
        raw = json.dumps(PUBMED_EUTILS_JSON)
        self.assertEqual(load_pubmed_json(raw)[0].paper_id, "12345678")
        with self.subTest("path"):
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "pubmed.json"
                path.write_text(raw, encoding="utf-8")
                self.assertEqual(load_pubmed_json(path)[0].paper_id, "12345678")
                self.assertEqual(load_pubmed_json(str(path))[0].paper_id, "12345678")

    def test_arxiv_atom_api_export(self) -> None:
        rec = load_arxiv_atom(ARXIV_ATOM)[0]
        self.assertEqual(rec.paper_id, "2401.12345v2")
        self.assertEqual(rec.title, "Deep Learning for Language Models")
        self.assertEqual(rec.abstract, "We study natural language processing. 1D->2D.")
        self.assertEqual(rec.year, 2024)
        self.assertEqual(rec.authors, ("Jane Doe", "John Smith"))
        self.assertEqual(rec.domain, "Computational Linguistics")
        self.assertEqual(rec.concepts, ("cs.CL", "cs.LG"))
        provenance = rec.provenance
        self.assertEqual(provenance["source"], "arxiv")
        self.assertEqual(provenance["source_format"], "arxiv-atom")
        self.assertEqual(provenance["arxiv_id"], "2401.12345v2")
        self.assertEqual(provenance["base_id"], "2401.12345")
        self.assertEqual(provenance["version"], "v2")
        self.assertEqual(provenance["source_id"], "2401.12345v2")
        self.assertEqual(provenance["original_id"], "http://arxiv.org/abs/2401.12345v2")
        self.assertEqual(provenance["source_url"], "http://arxiv.org/abs/2401.12345v2")
        self.assertEqual(provenance["pdf_url"], "http://arxiv.org/pdf/2401.12345v2")
        self.assertEqual(provenance["categories"], ["cs.CL", "cs.LG"])
        self.assertEqual(provenance["primary_category"], "cs.CL")
        self.assertEqual(provenance["published"], "2024-01-15T00:00:00Z")
        self.assertEqual(provenance["updated"], "2024-02-01T00:00:00Z")
        self.assertEqual(provenance["doi"], "10.1000/arxiv-example")
        self.assertEqual(provenance["journal_ref"], "Proceedings of Example 2024")
        json.dumps(rec.to_dict(), sort_keys=True)

    def test_arxiv_json_api_export(self) -> None:
        rec = load_arxiv_json(ARXIV_JSON)[0]
        self.assertEqual(rec.paper_id, "2401.54321v1")
        self.assertEqual(rec.title, "Machine Learning for Consensus")
        self.assertEqual(rec.abstract, "We prove consensus bounds for distributed systems.")
        self.assertEqual(rec.year, 2024)
        self.assertEqual(rec.authors, ("Alice Example", "Bob Example"))
        self.assertEqual(rec.domain, "Distributed Consensus")
        self.assertEqual(rec.concepts, ("cs.DC", "cs.LG"))
        self.assertEqual(rec.provenance["source_format"], "arxiv-json")
        self.assertEqual(rec.provenance["primary_category"], "cs.DC")
        self.assertEqual(rec.provenance["categories"], ["cs.DC", "cs.LG"])
        self.assertEqual(rec.provenance["doi"], "10.1000/arxiv-json")

    def test_mixed_batch_and_determinism(self) -> None:
        kwargs = {
            "pubmed_json": PUBMED_EUTILS_JSON,
            "arxiv_json": ARXIV_JSON,
            "arxiv_atom": ARXIV_ATOM,
        }
        first = load_abstract_batch(**kwargs)
        second = load_abstract_batch(**kwargs)
        self.assertEqual(len(first), 3)
        self.assertEqual([rec.to_dict() for rec in first], [rec.to_dict() for rec in second])
        self.assertEqual({rec.provenance["source"] for rec in first}, {"pubmed", "arxiv"})
        self.assertEqual(
            [rec.domain for rec in first],
            [rec.domain for rec in second],
        )

    def test_domain_inference_is_deterministic_and_category_aware(self) -> None:
        self.assertEqual(infer_domain("Clinical cancer patients"), "Biomedicine")
        self.assertEqual(infer_domain("", source="arxiv", categories=["cs.LG"]), "Machine Learning")
        self.assertEqual(infer_domain("", source="arxiv", categories=["cond-mat.supr-con"]), "Condensed Matter")
        self.assertEqual(infer_domain("Unknown topic", fallback="Custom Domain"), "Custom Domain")

    def test_provenance_records_flow_into_existing_pipeline(self) -> None:
        records = load_abstract_batch(pubmed_json=PUBMED_EUTILS_JSON, arxiv_atom=ARXIV_ATOM)
        passport = run_pipeline(records, seed=42)
        self.assertEqual(passport.corpus_size, 2)
        json.dumps(passport.to_dict(), sort_keys=True)
        again = run_pipeline(load_abstract_batch(pubmed_json=PUBMED_EUTILS_JSON, arxiv_atom=ARXIV_ATOM), seed=42)
        self.assertEqual(passport.digest, again.digest)


if __name__ == "__main__":
    unittest.main()
