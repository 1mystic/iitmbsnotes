/*  config.js — the only file you need to edit to rebrand the site.
 *  Loaded before everything else, so keep it plain JavaScript (no imports).            */
window.SITE_CONFIG = {
  /* ---- branding ---- */
  name: "iitmbsnotes",
  pageTitle: "iitmbsnotes",
  heroTitle: "Learn deep learning from first principles.",
  heroText: "Illustrated notes with derivations, solved examples, traps and exam patterns. Search everything, annotate as you read, print any note to PDF.",

  /* ---- content ---- */
  contentDir: "content/",                 // where your .md files live
  manifest: "content/manifest.json",      // list of notes (see README → "Adding a note")

  /* ---- collections (folders on the home page) ---- */
  // Notes at content/ root render as standalone cards.
  // Notes inside a listed folder render grouped under one folder card.
  // `folder` matches a sub-folder inside content/, or the `folder` of a
  // content/links.json entry (external pages that open in a new tab).
  collections: [
    { folder: "iitm-bs", title: "Deep Learning IITM BS", summary: "IITM BS course: weekly notes, cheat sheets, exam traps and solved Quiz 2 papers.", color: "blue", order: 1 },
    { folder: "iitm-bs/weekly-notes", title: "Weekly Notes", summary: "Full Weeks 1–9 lecture notes plus supplementary sheets.", color: "green", order: 1 },
    { folder: "granular-dl-concepts", title: "Granular DL Concepts", summary: "Single-topic deep dives: backpropagation, optimisers and derivations.", color: "green", order: 2 },
    { folder: "algorithmic-search", title: "Algorithmic and Search Problems", summary: "Algorithms and search: interactive visual essays plus the AI SMPS course collection.", color: "red", order: 3 },
    { folder: "data-science-iitm-bs", title: "Data Science IITM BS Notes", summary: "IITM BS Data Science: course syllabus, Machine Learning Practice notes and Tools in Data Science guides.", color: "yellow", order: 4 },
    { folder: "algorithmic-search/ai-smps-iitm", title: "AI: SMPS IITM", summary: "IITM BS AI course — Search Methods for Problem Solving: interactive labs, visual sites and the full notes.", color: "blue", order: 1 },
    { folder: "algorithmic-search/ai-smps-iitm/practice-assignments", title: "Practice Assignments (Weeks 5–8)", summary: "Practice assignment questions with fully worked solutions.", color: "red", order: 2 },
    { folder: "algorithmic-search/ai-smps-iitm/notes", title: "Notes", summary: "Week-wise notes, prep guide, guidebook, workbook and mock quiz.", color: "green", order: 1 }
  ],

  /* ---- look & feel ---- */
  defaultTheme: "light",                  // "system" | "light" | "dark"
  chips: true,                            // turn **[Ex]**, **[!]**, **[Exam]** … into small coloured chips
  badgeColors: {                          // chip label (lower case) → green | blue | red | yellow
    "intuition": "blue", "derivation": "green", "ex": "yellow", "!": "red", "exam": "red", "?": "blue"
  },
  tocDepth: 4,                            // deepest heading level shown in the table of contents

  /* ---- maths ---- */
  mathOutput: "html",                     // "html" (fast, light) or "htmlAndMathml" (screen-reader friendly, heavier)
  macros: {                               // available in every $...$ and $$...$$ (KaTeX macro syntax)
    "\\R": "\\mathbb{R}",
    "\\N": "\\mathbb{N}",
    "\\Z": "\\mathbb{Z}",
    "\\E": "\\mathbb{E}",
    "\\argmax": "\\operatorname*{arg\\,max}",
    "\\argmin": "\\operatorname*{arg\\,min}",
    "\\norm": "\\left\\lVert #1 \\right\\rVert",
    "\\abs": "\\left\\lvert #1 \\right\\rvert",
    "\\vect": "\\boldsymbol{#1}",
    "\\dd": "\\,\\mathrm{d}"
  }
};
