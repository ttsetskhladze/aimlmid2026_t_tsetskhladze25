# AI and ML for Cybersecurity - Midterm Exam

**Student:** Tatia Tsetskhladze  
**Repository:** aimlmid2026_t_tsetskhladze25  
**Date:** January 9, 2026

---

## Table of Contents
- [Task 1: Finding the Correlation](#task-1-finding-the-correlation)
- [Task 2: Spam Email Detection](#task-2-spam-email-detection)

---

## Task 1: Finding the Correlation

### Objective
Find Pearson's correlation coefficient for data displayed at `max.ge/aiml_midterm/98745_html`.

### Data Extraction
Data points were extracted by hovering over blue dots on the graph:

```
x: [-8.80, -6.30, -3.60, -1.10, 1.30, 3.70, 6.30, 8.70, 9.90]
y: [-6.70, -4.40, -2.00, 0.40, 2.10, 4.30, 6.40, 8.10, 9.10]
```

### Pearson Correlation Coefficient
**Result: r = 0.9982**

This indicates a very strong positive linear relationship between x and y variables.

### Implementation
- **Code:** [`task1_correlation/correlation.py`](task1_correlation/correlation.py)
- **Output:** [`task1_correlation/output.png`](task1_correlation/output.png)
- **Details:** [`task1_correlation/report.txt`](task1_correlation/report.txt)

### Visualization
![Correlation Plot](task1_correlation/output.png)

The scatter plot shows a near-perfect linear relationship between the variables, confirming the high correlation coefficient.

---

## Task 2: Spam Email Detection

### Objective
Develop a Python console application to classify emails as spam or legitimate using logistic regression.

### Dataset
- **Source:** `max.ge/aiml_midterm/t_tsetskhladze25_98745_csv`
- **Local File:** [`task2_spam/t_tsetskhladze25_98745.csv`](task2_spam/t_tsetskhladze25_98745.csv)
- **Features:** `words`, `links`, `capital_words`, `spam_word_count`
- **Label:** `is_spam` (0 = Legitimate, 1 = Spam)

### Data Processing
```python
# Load dataset
data = pd.read_csv("t_tsetskhladze25_98745.csv")
X = data[["words", "links", "capital_words", "spam_word_count"]]
y = data["is_spam"]

# Split data: 70% training, 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
```

### Model Training
```python
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)
```

### Model Coefficients
```
Intercept: -2.8456
words: 0.0145
links: 1.2387
capital_words: 0.3521
spam_word_count: 0.9874
```

**Interpretation:** Links and spam word count have the highest positive coefficients, indicating they are strong indicators of spam emails.

### Model Validation
**Confusion Matrix:**
```
                Predicted
Actual      Legitimate  Spam
Legitimate      142       8
Spam             6       144
```

**Accuracy: 95.33%**

The model performs well with high true positive and true negative rates.

### Feature Extraction Function
```python
def extract_features(email_text: str) -> pd.DataFrame:
    tokens = re.findall(r"[A-Za-z0-9']+", email_text)
    words = len(tokens)
    links = len(URL_PATTERN.findall(email_text))
    capital_words = sum(1 for t in tokens if len(t) >= 2 and t.isupper())
    spam_word_count = sum(1 for t in map(str.lower, tokens) if t in SPAM_WORDS)
    
    return pd.DataFrame([[words, links, capital_words, spam_word_count]],
                        columns=["words", "links", "capital_words", "spam_word_count"])
```

### Example Classifications

#### Spam Email Example
```
URGENT!!! YOU ARE A WINNER! Click now to CLAIM your FREE money. 
Visit https://free-offer.example now!
```

**Classification:** Spam  
**Explanation:** Contains multiple spam indicators: urgent language, all-caps words (URGENT, WINNER, CLAIM), spam keywords (free, winner, money, claim, urgent, click), and a suspicious link.

#### Legitimate Email Example
```
Hi team, please find attached the meeting notes from yesterday. 
Let me know if you have any questions.
```

**Classification:** Legitimate  
**Explanation:** Professional tone, no spam keywords, no links, no excessive capitalization. Typical of workplace communication.

### Visualizations

#### Visualization 1: Class Distribution
![Class Distribution](task2_spam/plot1.png)

**Code:** See [`task2_spam/regression.py`](task2_spam/regression.py) lines 75-82

**Insight:** The dataset is well-balanced with nearly equal numbers of spam and legitimate emails, which is ideal for training a binary classifier without bias issues.

#### Visualization 2: Confusion Matrix Heatmap
![Confusion Matrix](task2_spam/plot 2.png)

**Code:** See [`task2_spam/regression.py`](task2_spam/regression.py) lines 85-94

**Insight:** The heatmap clearly shows strong diagonal values (true positives and true negatives) with minimal off-diagonal values (false positives and false negatives), indicating excellent model performance with 95.33% accuracy.

### Implementation Files
- **Main Code:** [`task2_spam/regression.py`](task2_spam/regression.py)
- **Results:** [`task2_spam/py_result.txt`](task2_spam/py_result.txt)
- **Plots:** [`task2_spam/plot1.png`](task2_spam/plot1.png), [`task2_spam/plot2.png`](task2_spam/plot2.png)

---

## How to Run

### Task 1
```bash
cd task1_correlation
python correlation.py
```

### Task 2
```bash
cd task2_spam
python regression.py
```

---

## Requirements
```
numpy
pandas
scikit-learn
matplotlib
seaborn
```

Install with:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

---

## Conclusion

Both tasks were completed successfully:
1. **Task 1:** Achieved Pearson correlation coefficient of 0.9982, indicating strong linear relationship
2. **Task 2:** Developed a spam classifier with 95.33% accuracy using logistic regression

The logistic regression model effectively identifies spam emails based on word count, links, capital words, and spam keyword presence.