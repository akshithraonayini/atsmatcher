import os
import re
import pdfplumber
import docx
import spacy
from spacy.pipeline import EntityRuler
from typing import Set, Dict, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

TECH_SKILLS = {
    "python", "java", "c", "c++", "c#", "go", "golang", "javascript", "typescript", "ruby", "php", "kotlin", "swift", "rust", "scala",
    "sql", "mysql", "postgresql", "mongodb", "nosql", "redis", "elasticsearch", "hadoop", "spark", "hive", "pyspark",
    "pandas", "numpy", "matplotlib", "scikit-learn", "tensorflow", "keras", "pytorch", "nlp", "natural language processing",
    "computer vision", "opencv", "llm", "transformers", "xgboost", "lightgbm",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins", "github actions", "ci/cd",
    "react", "next.js", "node", "node.js", "express", "fastapi", "flask", "django", "spring", "spring boot",
    "git", "jira", "linux", "bash", "shell", "power bi", "tableau", "airflow",
    "data structures", "algorithms", "oop", "rest api", "microservices","system design"
}
TECH_SKILLS = {s.lower().strip() for s in TECH_SKILLS}
def extract_text_from_pdf(path: str) -> str:
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)

def extract_text_from_docx(path: str) -> str:
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in {".docx", ".doc"}:
        return extract_text_from_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
_PUNCT_RE = re.compile(r"[^\w\s\+#\.-]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+", flags=re.UNICODE)

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text
def build_spacy_skill_nlp(skills: Set[str]):
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    patterns = [{"label": "SKILL", "pattern": s} for s in sorted(skills, key=lambda x: (-len(x), x))]
    ruler.add_patterns(patterns)
    return nlp

_SKILL_TOKENIZER = re.compile(r"[a-z0-9][a-z0-9\+#\.\-]*", re.IGNORECASE)

def regex_skill_miner(text: str, skills: Set[str]) -> Set[str]:
    found = set()
    if not text:
        return found
    tokens = _SKILL_TOKENIZER.findall(text)
    joined = " ".join(tokens).lower()
    for s in skills:
        if s in joined:
            found.add(s)
    return found

def extract_skills(text: str, nlp=None, skills: Set[str] = None) -> Set[str]:
    if skills is None:
        skills = TECH_SKILLS
    if nlp is None:
        nlp = build_spacy_skill_nlp(skills)
    doc = nlp(text)
    spacy_skills = {ent.text.lower().strip() for ent in doc.ents if ent.label_ == "SKILL"}
    regex_skills = regex_skill_miner(text, skills)
    return spacy_skills.union(regex_skills)
_EMB_MODEL = None

def _get_embedder():
    global _EMB_MODEL
    if _EMB_MODEL is None:
        _EMB_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMB_MODEL

def semantic_similarity(a: str, b: str) -> float:
    model = _get_embedder()
    emb = model.encode([a, b], convert_to_numpy=True, normalize_embeddings=True)
    sim = float(np.dot(emb[0], emb[1]))
    return max(0.0, min(1.0, sim))

def tfidf_similarity(a: str, b: str) -> float:
    vect = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vect.fit_transform([a, b])
    sim = cosine_similarity(X[0], X[1])[0, 0]
    return float(max(0.0, min(1.0, sim)))
def skill_match_score(resume_skills: Set[str], jd_skills: Set[str]) -> Tuple[float, Set[str], Set[str]]:
    matched = resume_skills.intersection(jd_skills)
    missing = jd_skills.difference(resume_skills)
    denom = max(1, len(jd_skills))
    score = len(matched) / denom
    return float(score), matched, missing
def compute_scores(resume_text: str, jd_text: str) -> Dict[str, Any]:
    r_clean = clean_text(resume_text)
    j_clean = clean_text(jd_text)

    nlp = build_spacy_skill_nlp(TECH_SKILLS)
    r_skills = extract_skills(r_clean, nlp, TECH_SKILLS)
    j_skills = extract_skills(j_clean, nlp, TECH_SKILLS)

    sem_sim = semantic_similarity(r_clean, j_clean)
    tfidf_sim = tfidf_similarity(r_clean, j_clean)
    combined_similarity = 0.7 * sem_sim + 0.3 * tfidf_sim

    skill_score, matched, missing = skill_match_score(r_skills, j_skills)

    final_ats = 0.6 * combined_similarity + 0.4 * skill_score

    return {
        "semantic_similarity": sem_sim,
        "tfidf_similarity": tfidf_sim,
        "combined_similarity": combined_similarity,
        "skill_match_score": skill_score,
        "final_ats_score": final_ats,
        "resume_skills": sorted(r_skills),
        "jd_skills": sorted(j_skills),
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
    }
def pretty_print(results: Dict[str, Any]):
    def pct(x):
        return f"{x*100:.1f}%"
    print("==== ATS RESULTS ====")
    print(f"Semantic Similarity : {pct(results['semantic_similarity'])}")
    print(f"TF-IDF Similarity   : {pct(results['tfidf_similarity'])}")
    print(f"Combined Similarity : {pct(results['combined_similarity'])}")
    print(f"Skill Match         : {pct(results['skill_match_score'])}")
    print("----------------------")
    print(f"FINAL ATS SCORE     : {pct(results['final_ats_score'])}")
    print("\nMatched Skills:", ", ".join(results['matched_skills']) or "-")
    print("Missing Skills:", ", ".join(results['missing_skills']) or "-")
from tkinter import Tk, filedialog
def select_file(title="Select a file"):
    Tk().withdraw()  # Hide the Tkinter root window
    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=[("Documents", "*.pdf *.docx")]
    )
    return file_path
def extract_text(file_path):
    if file_path.endswith(".pdf"):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() + "\n"
        return text.strip().lower()
    
    elif file_path.endswith(".docx"):
        doc = docx.Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs])
        return text.strip().lower()
    
    else:
        raise ValueError("Unsupported file type! Please upload PDF or DOCX.")

# matcher.py
# all your functions here: extract_text, compute_scores, pretty_print, etc.

if __name__ == "__main__":
    # CLI test mode
    resume_path = input("📄 Enter the full path to your Resume (PDF or DOCX): ").strip('"')
    jd_path = input("💼 Enter the full path to your Job Description (PDF or DOCX): ").strip('"')

    resume_text = extract_text(resume_path)
    jd_text = extract_text(jd_path)

    results = compute_scores(resume_text, jd_text)
    pretty_print(results)
