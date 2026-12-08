---
language:
- en
tags:
- kenlm
- n-gram
- text-detection
- hrcg
---

# HRCG Human-Reference KenLM Models

Original frozen statistical language models for the AAAI 2027 paper:

**Training-Free Detection of LLM-Generated Text via Human-Reference Cross-Order Gain**

## Authors

Usman Ahmed, Chaowei Zhang, Khan Hasanozzaman,
Longwei Wang, Lalarukh Haseeb Akhtar Abdul Rehman,
and Yang Yi.

Corresponding author: Chaowei Zhang, Yangzhou University.

## Model description

HRCG measures normalized predictability gain between fixed
human-reference 2-gram and 4-gram KenLM models.
HRCG-S standardizes this gain using a length-conditioned
human-only null distribution.

No neural language-model inference is required.

## Verified model artifacts


| Model | Bytes | SHA-256 |
|---|---:|---|
| umbc_2gram.binary | 4040397172 | b6dcd26d3dcf6bbc12b5e3b06f1dd8a4f103a940a831a33c929da9632f94a876 |
| umbc_4gram.binary | 25764376059 | 7e504019608e58d4f44dbc07a53acf489d4555aaf092205c833ace21732cd245 |

Verified model revision: `56181f9923a07d291227248d8573a4291197817d`

Both models are original experimental binaries.
Their remote sizes and SHA-256 checksums have been verified.


## Implementation and reproducibility

https://github.com/Usman5144/HRCG

The GitHub repository includes source code, numerical evaluation
records, calibration statistics and reproduction scripts.


## Human-reference corpus attribution

The statistical reference models were estimated from the
cleaned UMBC WebBase corpus.

Source corpus: Lushan Han, UMBC Ebiquity Lab.
Source license: Creative Commons Attribution 3.0 Unported.

Corpus: https://ebiquity.umbc.edu/resource/html/id/351

License: https://creativecommons.org/licenses/by/3.0/

Reference: Han, L., Kashyap, A. L., Finin, T.,
Mayfield, J., and Weese, J. (2013).
UMBC EBIQUITY-CORE: Semantic Textual Similarity Systems.
Proceedings of the Second Joint Conference on
Lexical and Computational Semantics.

The raw corpus is not redistributed.
The source corpus license is distinct from the licensing
of the research code and derived model artifacts.


## Limitations

Detection performance depends on the reference corpus,
candidate length, generator and target domain.
Deployment thresholds require appropriate human reference data.
Detector scores are not definitive proof of AI authorship.
