# AFL ErrorSense

A tool that checks a student's DFA and predicts the type of mistake in it.

## How it works
1. The student's DFA is compared with the correct DFA on 511 test strings.
2. If it is wrong, a Random Forest model predicts the mistake: start state, accepting state or transition.
   
**Live app** https://aflerrorsense-f5irbs6za8pr8wjezuktrq.streamlit.app/

## Results (test data: 9 questions not used in training)
| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Random Forest | 0.979 | 0.957 |
| Decision Tree | 0.907 | 0.874 |
| Logistic Regression | 0.895 | 0.834 |

## How to run
    pip install streamlit pandas scikit-learn
    streamlit run app.py

## Future work
- Test on real student answers
- Student understanding analyzer and progress dashboard
