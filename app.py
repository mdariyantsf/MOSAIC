from __future__ import annotations
import streamlit as st
import pandas as pd
import plotly.express as px
from mosaic.curriculum import load_curriculum
from mosaic.ai_engine import MosaicAI, train_and_evaluate
from mosaic.learning import grade_quiz, diagnose_notes, build_learning_path
from mosaic.storage import save_progress, load_progress
from mosaic.mastery import update_concept_map, recommend_concepts
from mosaic.evaluation import compare_model_to_baseline

st.set_page_config(page_title="MOSAIC | Learning Intelligence", page_icon="◈", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] {font-family:Arial,sans-serif;}
.stApp {background:linear-gradient(135deg,#f7f8fc 0%,#eef2fb 100%);}
.block-container {padding-top:1.7rem; max-width:1180px;}
.hero {padding:2rem 2.1rem;border-radius:24px;background:linear-gradient(120deg,#172554,#253d72 60%,#42618f);color:white;margin-bottom:1.3rem;box-shadow:0 12px 32px #1e31551c;}
.hero h1 {font-family:Manrope,sans-serif;font-size:2.5rem;letter-spacing:-1.4px;margin:0;}
.hero p {color:#dbeafe;margin:.55rem 0 0 0;font-size:1.02rem;max-width:760px;}
.eyebrow {font-size:.72rem;letter-spacing:2px;text-transform:uppercase;color:#9cc4ff;font-weight:700;}
.panel {background:white;border:1px solid #e4e9f2;border-radius:18px;padding:1.1rem 1.25rem;margin-bottom:.8rem;}
.smallmuted {color:#64748b;font-size:.88rem;}
div[data-testid="stMetric"] {background:white;border:1px solid #e4e9f2;padding:14px 16px;border-radius:16px;}
.stButton>button {border-radius:11px;font-weight:700;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_lessons():
    return load_curriculum()

@st.cache_resource
def get_ai():
    ai, metrics = MosaicAI.load_or_train()
    return ai, metrics

lessons = get_lessons()
ai, _ = get_ai()

if "learner_id" not in st.session_state:
    st.session_state.learner_id = "learner-01"
if "quiz_result" not in st.session_state:
    st.session_state.quiz_result = None

with st.sidebar:
    st.markdown("## ◈ MOSAIC")
    st.caption("A local-first learning intelligence prototype")
    page = st.radio("Workspace", ["Learning studio", "My progress", "Model & methodology", "About MOSAIC"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Learner workspace**")
    st.session_state.learner_id = st.text_input("Pseudonymous learner ID", value=st.session_state.learner_id, help="Use a nickname or code, not your real name. Progress stays in a local JSON file.")
    learner_id_valid = bool(st.session_state.learner_id) and all(c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in st.session_state.learner_id)
    if not learner_id_valid:
        st.warning("Use only letters, numbers, hyphens or underscores in this ID.")
    st.caption("No account, API key or cloud AI service is required.")
    st.divider()
    st.caption("Created by Md. Ariyan Tausif · Ryze Hacks 2026")

st.markdown('<div class="hero"><div class="eyebrow">LEARNING THAT CONNECTS THE DOTS</div><h1>MOSAIC</h1><p>Move beyond memorising answers. Build a connected picture of what you understand, where your reasoning is fragile, and what to practise next.</p></div>', unsafe_allow_html=True)

if page == "Learning studio":
    c1,c2,c3 = st.columns(3)
    c1.metric("Learning domains", len({x['subject'] for x in lessons}))
    c2.metric("Concept checkpoints", sum(len(x['concepts']) for x in lessons))
    c3.metric("Practice questions", sum(len(x['questions']) for x in lessons))
    learner_record = load_progress(st.session_state.learner_id) if learner_id_valid else {"mastery": {}}
    mastery_state = learner_record.get("mastery", {})
    if mastery_state:
        weakest = recommend_concepts(mastery_state, limit=3)
        st.markdown("### Your current practice priorities")
        priority_cols = st.columns(len(weakest))
        for col, (concept_name, probability) in zip(priority_cols, weakest):
            with col:
                st.metric(concept_name, f"{probability:.0%} estimated mastery")
        st.caption("Estimated with a simple Bayesian Knowledge Tracing (BKT) model from your quiz outcomes. It is a practice-planning signal, not a certified ability score.")
    st.markdown("### Choose a learning module")
    subjects = ["All subjects"] + sorted({x["subject"] for x in lessons})
    selected_subject = st.selectbox("Filter by subject", subjects)
    visible = [x for x in lessons if selected_subject == "All subjects" or x["subject"] == selected_subject]
    cols = st.columns(2)
    for i, lesson in enumerate(visible):
        with cols[i % 2]:
            st.markdown(f'<div class="panel"><div class="smallmuted">{lesson["subject"].upper()} · {lesson["level"]}</div><h3 style="margin:.35rem 0">{lesson["title"]}</h3><p>{lesson["summary"]}</p><div class="smallmuted">{len(lesson["concepts"])} concepts · {lesson["read_minutes"]} min</div></div>', unsafe_allow_html=True)
            with st.expander(f"Open module: {lesson['title']}", expanded=False):
                st.markdown("#### Concept map")
                for concept in lesson["concepts"]:
                    st.markdown(f"**{concept['name']}**  \n{concept['explanation']}")
                st.divider()
                st.markdown("#### Check your understanding")
                answers = {}
                for qi, q in enumerate(lesson["questions"]):
                    answers[qi] = st.radio(q["prompt"], q["options"], key=f"{lesson['id']}_{qi}", index=None)
                if st.button("Evaluate my answers", key=f"grade_{lesson['id']}", type="primary"):
                    if not learner_id_valid:
                        st.error("Enter a valid pseudonymous learner ID in the sidebar before saving progress.")
                    elif any(v is None for v in answers.values()):
                        st.warning("Please answer every question before evaluating.")
                    else:
                        index_answers = {qi: q["options"].index(answers[qi]) for qi,q in enumerate(lesson["questions"])}
                        result = grade_quiz(lesson, index_answers)
                        st.session_state.quiz_result = {"lesson_id":lesson["id"],"score":result.score,"total":result.total,"review":result.review_concepts}
                        current_record = load_progress(st.session_state.learner_id)
                        previous_mastery = current_record.get("mastery", {})
                        outcomes = {q["concept"]: index_answers[i] == q["answer_index"] for i, q in enumerate(lesson["questions"])}
                        new_mastery = update_concept_map(previous_mastery, outcomes)
                        save_progress(st.session_state.learner_id, lesson["id"], result.score, result.total, mastery=new_mastery)
                        st.success(f"Score: {result.score}/{result.total}")
                        st.markdown("**Updated concept mastery estimates**")
                        for concept_name in outcomes:
                            st.write(f"{concept_name}: {new_mastery[concept_name]:.0%}")
                        for q in lesson["questions"]:
                            st.markdown(f"**{q['concept']}** — {q['why']}")
                        if result.review_concepts:
                            st.info("Revisit these concepts: " + ", ".join(result.review_concepts))
                        else:
                            st.balloons()
                            st.success("All concept checkpoints passed. Try explaining the ideas in a new context.")
    st.divider()
    st.markdown("### Explain a concept in your own words")
    st.write("Choose a concept and write an explanation. MOSAIC's locally trained text model gives a cautious diagnostic estimate; it is not a teacher or a definitive grade.")
    concept_options = [(lesson, concept) for lesson in lessons for concept in lesson["concepts"]]
    labels = [f"{l['subject']} · {c['name']}" for l,c in concept_options]
    chosen = st.selectbox("Concept", range(len(labels)), format_func=lambda x: labels[x])
    chosen_lesson, chosen_concept = concept_options[chosen]
    response = st.text_area("Your explanation", placeholder="Explain the idea in your own words, including why or how it works…", height=130)
    if st.button("Analyse my explanation", type="primary"):
        if len(response.split()) < 3:
            st.warning("Write at least a short complete explanation so there is enough evidence to analyse.")
        else:
            diagnosis = ai.diagnose(chosen_concept["explanation"], response)
            colour = {"strong":"success","developing":"warning","misconception":"error"}[diagnosis.label]
            getattr(st, colour)(f"Model estimate: {diagnosis.label.title()} · confidence {diagnosis.confidence:.0%}")
            st.write(diagnosis.feedback)
            st.caption(f"Lexical similarity indicator: {diagnosis.similarity:.2f}. This measures word overlap, not deep semantic understanding. {diagnosis.caveat}")
            with st.expander("Compare with the concept reference"):
                st.write(chosen_concept["explanation"])

    st.divider()
    st.markdown("### Explore your own study notes")
    notes = st.text_area("Paste a short section of notes", placeholder="Paste notes from any subject. Avoid personal or sensitive information.", height=120, key="notes_input")
    all_concepts = [c for l in lessons for c in l["concepts"]]
    if st.button("Find related concepts"):
        if len(notes.split()) < 5:
            st.warning("Add a little more text to make concept matching useful.")
        else:
            matches = diagnose_notes(notes, all_concepts, ai)
            st.markdown("**Closest curriculum matches (lexical overlap only)**")
            for match in matches[:5]:
                st.write(f"**{match['name']}** · overlap {match['overlap']:.0%}")
                st.progress(min(1.0, match["overlap"]))
            st.caption("This is a transparent keyword-overlap aid, not a claim that MOSAIC understands every subject or has read the full curriculum.")

elif page == "My progress":
    st.markdown("### Your learning history")
    if not learner_id_valid:
        st.error("Enter a valid pseudonymous learner ID in the sidebar.")
        st.stop()
    progress = load_progress(st.session_state.learner_id)
    attempts = progress.get("attempts", [])
    if not attempts:
        st.info("No saved attempts yet. Complete a module quiz in Learning studio to build your progress record.")
    else:
        df = pd.DataFrame(attempts)
        df["percent"] = (df["score"] / df["total"] * 100).round(1)
        avg = float(df["percent"].mean())
        a,b,c = st.columns(3)
        a.metric("Attempts", len(df)); b.metric("Average score", f"{avg:.1f}%"); c.metric("Modules tried", df["lesson_id"].nunique())
        mastery = progress.get("mastery", {})
        if mastery:
            st.markdown("#### Concept mastery estimates")
            mastery_df = pd.DataFrame([{"Concept":k,"Estimated mastery":v} for k,v in mastery.items()]).sort_values("Estimated mastery")
            st.dataframe(mastery_df, use_container_width=True, hide_index=True)
            fig_mastery = px.bar(mastery_df, x="Estimated mastery", y="Concept", orientation="h", range_x=[0,1], title="Bayesian Knowledge Tracing estimates")
            st.plotly_chart(fig_mastery, use_container_width=True)
        fig = px.line(df.reset_index(), x="index", y="percent", markers=True, title="Quiz performance across attempts", labels={"index":"Attempt","percent":"Score (%)"})
        fig.update_yaxes(range=[0,100]); fig.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df[["timestamp","lesson_id","score","total","percent"]], use_container_width=True, hide_index=True)
        if st.button("Clear my local progress"):
            from pathlib import Path
            path = Path(__file__).resolve().parent / "user_data" / f"{st.session_state.learner_id}.json"
            if path.exists(): path.unlink()
            st.rerun()

elif page == "Model & methodology":
    st.markdown("### The MOSAIC response-diagnosis model")
    st.write("MOSAIC uses two distinct local models: (1) a Bayesian Knowledge Tracing (BKT) mastery estimator updated from quiz outcomes, and (2) a small supervised Decision Tree that classifies reference/response text patterns. No external LLM or inference API is called.")
    with st.spinner("Evaluating the model on a held-out split…"):
        metrics = compare_model_to_baseline()
    m1,m2,m3 = st.columns(3)
    m1.metric("Labelled examples", metrics["examples"])
    m2.metric("Model accuracy", f"{metrics['model_accuracy']:.1%}")
    m3.metric("Model macro-F1", f"{metrics['model_macro_f1']:.3f}")
    st.markdown("#### Comparison with a simple lexical baseline")
    comparison = pd.DataFrame({"Method":["TF–IDF + Logistic Regression","Lexical-overlap baseline"],"Accuracy":[metrics["model_accuracy"],metrics["baseline_accuracy"]],"Macro-F1":[metrics["model_macro_f1"],metrics["baseline_macro_f1"]]})
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.caption(f"Fixed random seed 42; stratified 25% holdout ({metrics['test_examples']} examples). Small curated dataset: these numbers are an engineering smoke-test, not evidence of general educational validity.")
    st.markdown("#### Adaptive mastery model: Bayesian Knowledge Tracing")
    st.write("For each concept, BKT updates an estimated probability of mastery using a learner's correct/incorrect answer, with explicit assumptions for prior mastery, guessing, slipping, and learning. Defaults are initial mastery 0.20, guess 0.20, slip 0.10, and learn 0.15. These are illustrative starting parameters, not calibrated to this population. The app uses the lowest estimated mastery values to suggest practice priorities.")
    st.markdown("#### What the models can and cannot claim")
    st.markdown("- It can produce a rough text-pattern classification against a provided reference explanation.\n- It does not verify facts, infer a learner's age, or diagnose learning disabilities.\n- It may misclassify short answers, paraphrases, multilingual responses, spelling variants, or domain-specific terminology.\n- It has not been validated with real learners or independent educators.\n- Quiz correctness is deterministic answer-key scoring; it is separate from the ML diagnosis.")

elif page == "About MOSAIC":
    st.markdown("### Why MOSAIC?")
    st.write("Many study tools focus on delivering explanations or generating more questions. MOSAIC explores a different workflow: connect a concept to evidence of understanding, identify the idea that needs review, and guide a learner toward a deliberate next practice step.")
    st.markdown("#### Current scope")
    st.markdown("- Six starter modules across biology, physics, mathematics, computer science, history, and language/writing.\n- Concept explanations, answer-key practice, and per-concept review prompts.\n- Local response-pattern model and transparent note-to-concept lexical matching.\n- Pseudonymous local progress history.\n- No account, cloud model, or paid API required.")
    st.markdown("#### Accessibility and privacy")
    st.write("The interface uses text-first controls and works with a standard browser. Progress is stored locally under a pseudonymous learner ID. Do not enter real names, contact details, sensitive information, or private school records. The current prototype is primarily English-language; multilingual quality has not been validated.")
    st.markdown("#### Creator")
    st.write("Md. Ariyan Tausif")

st.markdown("<hr><div class='smallmuted'>MOSAIC is an experimental educational prototype, not an accredited assessment system. Use its feedback as a study aid, not as a final judgement of ability.</div>", unsafe_allow_html=True)
