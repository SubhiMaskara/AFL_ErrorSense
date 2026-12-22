# AFL ErrorSense - Streamlit app
import itertools
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

QUESTIONS = {
    "Ends with 01": {
        "start": 0, "accepting": [2],
        "moves": {(0, "0"): 1, (0, "1"): 0, (1, "0"): 1, (1, "1"): 2, (2, "0"): 1, (2, "1"): 0},
    },
    "Even number of 1s": {
        "start": 0, "accepting": [0],
        "moves": {(0, "0"): 0, (0, "1"): 1, (1, "0"): 1, (1, "1"): 0},
    },
    "Contains 11": {
        "start": 0, "accepting": [2],
        "moves": {(0, "0"): 0, (0, "1"): 1, (1, "0"): 0, (1, "1"): 2, (2, "0"): 2, (2, "1"): 2},
    },
    "No two 1s in a row": {
        "start": 0, "accepting": [0, 1],
        "moves": {(0, "0"): 0, (0, "1"): 1, (1, "0"): 0, (1, "1"): 2, (2, "0"): 2, (2, "1"): 2},
    },
    "Length is a multiple of 3": {
        "start": 0, "accepting": [0],
        "moves": {(0, "0"): 1, (0, "1"): 1, (1, "0"): 2, (1, "1"): 2, (2, "0"): 0, (2, "1"): 0},
    },
}

ADVICE = {
    "start_state_error": "The DFA behaves as if it begins in the wrong state. Check which state should be the start state.",
    "accepting_state_error": "The arrows may be fine, but the set of accepting states looks wrong. Check which states should have a double circle.",
    "transition_error": "At least one arrow goes to the wrong state. Trace the failing strings through your DFA and find where the path goes wrong.",
}

def end_state(dfa, text):
    state = dfa["start"]
    for ch in text:
        state = dfa["moves"][(state, ch)]
    return state

def accepts(dfa, text):
    return end_state(dfa, text) in dfa["accepting"]

def arrows_used(dfa, text):
    used, state = set(), dfa["start"]
    for ch in text:
        used.add((state, ch))
        state = dfa["moves"][(state, ch)]
    return used

def make_test_strings(max_len):
    strings = [""]
    for length in range(1, max_len + 1):
        for combo in itertools.product("01", repeat=length):
            strings.append("".join(combo))
    return strings

TEST_STRINGS = make_test_strings(8)

def find_failures(correct_dfa, student_dfa):
    return [t for t in TEST_STRINGS if accepts(correct_dfa, t) != accepts(student_dfa, t)]

def make_clues(correct_dfa, student_dfa, failures):
    n = len(failures)
    end_all, end_fail, arrow_all, arrow_fail = {}, {}, {}, {}
    for t in TEST_STRINGS:
        e = end_state(correct_dfa, t)
        end_all[e] = end_all.get(e, 0) + 1
        for a in arrows_used(correct_dfa, t):
            arrow_all[a] = arrow_all.get(a, 0) + 1
    for t in failures:
        e = end_state(correct_dfa, t)
        end_fail[e] = end_fail.get(e, 0) + 1
        for a in arrows_used(correct_dfa, t):
            arrow_fail[a] = arrow_fail.get(a, 0) + 1
    return {
        "fail_rate": n / len(TEST_STRINGS),
        "false_accept_share": sum(accepts(student_dfa, t) for t in failures) / n,
        "fails_on_empty": int("" in failures),
        "shortest_wrong_string": min(len(t) for t in failures),
        "fail_in_one_end_state": max(end_fail.values()) / n,
        "end_state_fully_failing": max(end_fail[q] / end_all[q] for q in end_fail),
        "fail_share_one_arrow": max(arrow_fail.values(), default=0) / n,
        "arrow_failure_precision": max((arrow_fail[a] / arrow_all[a] for a in arrow_fail), default=0),
    }

@st.cache_resource
def load_model():
    df = pd.read_csv("errorsense_dataset.csv")
    X = df.drop(columns=["question", "mistake"])
    y = df["mistake"]
    model = RandomForestClassifier(n_estimators=200, max_depth=5,
                                   class_weight="balanced", random_state=0)
    model.fit(X, y)
    return model, list(X.columns)

def predict_mistake(correct_dfa, student_dfa, failures):
    model, columns = load_model()
    clues = make_clues(correct_dfa, student_dfa, failures)
    row = pd.DataFrame([clues])[columns]
    probs = pd.Series(model.predict_proba(row)[0], index=model.classes_)
    return probs.idxmax(), probs

def main():
    st.set_page_config(page_title="AFL ErrorSense")
    st.title("AFL ErrorSense")
    st.write("Build a DFA for the question. The app checks it, and if it is wrong, "
             "it predicts what kind of mistake you made.")

    question = st.selectbox("Choose a question", list(QUESTIONS))
    correct_dfa = QUESTIONS[question]
    ref_states = len(set(s for s, _ in correct_dfa["moves"]))

    st.subheader("Your DFA")
    st.caption("The boxes start filled with the correct answer. Change something to see how the app reacts.")

    n = int(st.number_input("Number of states", min_value=1, max_value=6,
                            value=ref_states, key=f"n_{question}"))
    states = list(range(n))

    start = st.selectbox("Start state", states,
                         index=min(correct_dfa["start"], n - 1), key=f"start_{question}_{n}")
    accepting = st.multiselect("Accepting states", states,
                               default=[s for s in correct_dfa["accepting"] if s < n],
                               key=f"acc_{question}_{n}")

    st.write("Transitions")
    moves = {}
    for q in states:
        cols = st.columns(2)
        for j, symbol in enumerate("01"):
            default = correct_dfa["moves"].get((q, symbol), 0)
            default = default if default < n else 0
            moves[(q, symbol)] = cols[j].selectbox(
                f"State {q}, reading {symbol}, goes to", states,
                index=default, key=f"t_{question}_{n}_{q}_{symbol}")

    if st.button("Check my DFA"):
        student_dfa = {"start": start, "accepting": accepting, "moves": moves}
        failures = find_failures(correct_dfa, student_dfa)

        if len(failures) == 0:
            st.success("Your DFA is correct.")
            return

        st.error(f"Your DFA is wrong: it disagrees with the correct DFA on "
                 f"{len(failures)} of {len(TEST_STRINGS)} test strings.")
        st.write("Examples of strings it gets wrong:", ", ".join(repr(t) for t in failures[:6]))

        guess, probs = predict_mistake(correct_dfa, student_dfa, failures)
        st.subheader("Predicted mistake: " + guess.replace("_", " "))
        st.write(ADVICE[guess])
        st.bar_chart(probs)
        st.caption("This is a prediction from a trained model, not a proof. "
                   "The check above (correct or wrong) is exact; the mistake type is an estimate.")

if __name__ == "__main__":
    main()
