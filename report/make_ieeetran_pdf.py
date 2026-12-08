"""Build the standard IEEEtran (conference, two-column) edition.

The IEEE Access class is the canonical artifact (``CG_Lens_Project_Report.tex``).
This script reuses its abstract, keywords and body verbatim and rewrites only the
front matter, so both PDFs report the same v4.1 numbers.  Build with pdfLaTeX
from ``report/``.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "CG_Lens_Project_Report.tex"
OUT = HERE / "CG_Lens_Project_Report_IEEEtran.tex"

PREAMBLE = r"""\documentclass[conference,a4paper]{IEEEtran}
\pdfoutput=1

% Standard IEEEtran conference edition.  Generated from
% CG_Lens_Project_Report.tex by make_ieeetran_pdf.py; edit the source, not this.
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{url}
\usepackage{enumitem}
\usepackage{textcomp}
\usepackage{stfloats}
\usepackage[hidelinks]{hyperref}

\hypersetup{
  pdftitle={CG Lens: MRI Reconstruction, Patient-Disjoint SVM Classification, and Quantum-Kernel Cost Models},
  pdfauthor={Nihal Jesuraj; Shoham Prasad Padhi},
  pdfsubject={IEEEtran conference manuscript},
  pdfkeywords={MRI reconstruction, total variation, conjugate gradient, iteratively reweighted least squares, support vector machine, sequential minimal optimization, patient-disjoint validation, quantum kernel}
}

% ---------- spacing ----------
\setlength{\abovedisplayskip}{4pt}
\setlength{\belowdisplayskip}{4pt}
\setlength{\abovedisplayshortskip}{2pt}
\setlength{\belowdisplayshortskip}{2pt}

\newcommand{\AH}{A^{\mathrm{H}}}
\newcommand{\etal}{\textit{et al.}}
\newcommand{\EOD}{}

\begin{document}

\title{CG Lens: MRI Reconstruction, Patient-Disjoint SVM Classification, and Quantum-Kernel Cost Models\thanks{This work received no external funding. The code and earlier internal artefacts use the working name \emph{ReconLens}; both names refer to the same project.}}

\author{%
\IEEEauthorblockN{Nihal Jesuraj}
\IEEEauthorblockA{Department of Computer Science and Engineering (Artificial Intelligence)\\
Amrita Vishwa Vidyapeetham\\
Bengaluru, India\\
nihaljesuraj@gmail.com}
\and
\IEEEauthorblockN{Shoham Prasad Padhi}
\IEEEauthorblockA{Department of Computer Science and Engineering (Artificial Intelligence)\\
Amrita Vishwa Vidyapeetham\\
Bengaluru, India}
}

\maketitle

"""


def slice_block(text: str, begin: str, end: str) -> str:
    i = text.index(begin)
    j = text.index(end, i) + len(end)
    return text[i:j]


def main() -> None:
    text = SRC.read_text()
    abstract = slice_block(text, r"\begin{abstract}", r"\end{abstract}")
    keywords = slice_block(text, r"\begin{IEEEkeywords}", r"\end{IEEEkeywords}")
    body = text[text.index(r"\section{Introduction}"):]
    body = body.replace("\\EOD\n", "").replace("\\EOD", "")

    OUT.write_text(
        PREAMBLE
        + abstract
        + "\n\n"
        + keywords
        + "\n\n"
        + body
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
