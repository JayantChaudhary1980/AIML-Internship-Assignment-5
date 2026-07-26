# Employee Attrition Prediction using Decision Tree and Random Forest Classification

**Name:**
Jayant Chaudhary

**Application No.:**
IN26011386

**University Registration No.:**
23BCE10085

**University:**
VIT Bhopal University

**Internship:**
Artificial Intelligence and Machine Learning Internship – Batch 2(B) - 6:00 PM - 8:00 PM

## Objective
To identify employees likely to leave the organization based on demographic, professional and work-related attributes, by building and comparing Decision Tree and Random Forest classification models.

## Dataset Link
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Methodology
1. Loaded the dataset and checked first 5 rows, shape (1470, 35), dataset info and summary statistics.
2. Identified numerical features and the target variable (Attrition).
3. Checked for missing values (none found).
4. Removed unnecessary columns: EmployeeCount, EmployeeNumber, Over18, StandardHours (constant or ID-like columns with no predictive value).
5. Encoded the target variable (Yes/No to 1/0) and all remaining categorical columns using Label Encoding.
6. Split data into 80% train and 20% test (1176 training rows, 294 testing rows).
7. Trained a Decision Tree Classifier (Model 1) and a Random Forest Classifier with 100 estimators (Model 2) on the same training data.
8. Predicted attrition on test data and evaluated both models using Accuracy, Precision, Recall, F1-Score and Confusion Matrix.
9. Plotted a Feature Importance chart for the Random Forest model.
10. Bonus: tested Random Forest with n_estimators=300 to observe the effect of increasing the number of trees.

## Results

### Decision Tree
Accuracy: 0.7993
Precision: 0.2368
Recall: 0.2308
F1 Score: 0.2338

Confusion Matrix:
```
[[226  29]
 [ 30   9]]
```

### Random Forest (100 estimators)
Accuracy: 0.8810
Precision: 0.8333
Recall: 0.1282
F1 Score: 0.2222

Confusion Matrix:
```
[[254   1]
 [ 34   5]]
```

## Model Comparison
Observations:
- Random Forest achieved much higher accuracy (88.1%) and precision (83.3%) compared to Decision Tree (79.9% accuracy, 23.7% precision), showing it makes far fewer false positive predictions for attrition.
- However, both models struggled with recall for the attrition class — Decision Tree caught 23% of actual attrition cases while Random Forest caught only 12.8%, meaning Random Forest is very conservative and misses more employees who actually leave.
- This tradeoff happens because of class imbalance in the dataset (far fewer employees attrite than stay), which pushes both models, especially Random Forest, toward predicting "No Attrition" more often.
- The F1 scores for both models are fairly close (0.234 for Decision Tree vs 0.222 for Random Forest), showing that despite Random Forest's higher accuracy, it doesn't necessarily balance precision and recall better than the Decision Tree for the minority class.

### Bonus: Hyperparameter Tuning
Changed `n_estimators` in Random Forest from 100 to 300.

Result: Accuracy = 0.8741, Precision = 0.6667, Recall = 0.1026, F1 Score = 0.1778

Increasing n_estimators from 100 to 300 slightly decreased accuracy, precision, recall and F1 score compared to the 100-estimator model. This suggests that for this dataset, adding more trees beyond 100 does not meaningfully improve performance and may even add noise or overfit slightly on the minority class, since the imbalance in the data is the bigger bottleneck rather than the number of trees.

## Conclusion
We built and compared two classification models, Decision Tree and Random Forest, to predict employee attrition using the IBM HR Analytics dataset. After preprocessing (removing unnecessary columns like EmployeeCount and EmployeeNumber, encoding categorical variables), both models were trained on the same training data and evaluated on the test data. Random Forest performed better than Decision Tree in terms of accuracy and precision, correctly identifying attrition cases with much higher confidence, but it had lower recall, missing more actual attrition cases than the Decision Tree. Random Forest generally outperforms Decision Trees because it builds multiple trees on different subsets of data and features and averages their predictions, which reduces overfitting and variance compared to a single tree. However, in this dataset, the class imbalance between employees who stay and those who leave affected recall for both models. One limitation of Decision Trees is that they can easily overfit the training data, especially when grown deep without pruning, leading to poor generalization on unseen data. One limitation of Random Forest is that it is less interpretable than a single Decision Tree since it combines many trees into an ensemble, and it can also be more computationally expensive to train and predict with, especially with a large number of estimators, while still struggling with imbalanced classes without additional techniques like class weighting or resampling.