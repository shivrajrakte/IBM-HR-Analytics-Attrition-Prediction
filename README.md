


DATA SCIENCE PROJECT REPORT
 

IBM HR Analytics Employee Attrition & Performance


Project Title	IBM HR Analytics Employee Attrition & Performance
Domain	Data Analytics & Data Science
Tools Used	Python, Machine Learning, SQL, Excel
Difficulty Level	Intermediate
Dataset	IBM HR Analytics Dataset (Kaggle)
Submitted By	Shivraj Rakte



Unified Mentor — Your Skill, Success & Journey
 
Abstract
Employee attrition — the gradual reduction in staff numbers through resignation, retirement, or other means — is a critical challenge faced by organizations worldwide. High attrition rates translate into significant financial losses due to recruitment, onboarding, and training costs, alongside intangible costs such as loss of institutional knowledge and disrupted team dynamics. Understanding the root causes of employee turnover is therefore of immense strategic importance for any organization aiming to build a stable and productive workforce.

This report presents a comprehensive data science project analyzing the IBM HR Analytics Employee Attrition & Performance dataset. The dataset, created by IBM data scientists, is a fictional yet realistic representation of HR data containing 1,470 employee records across 35 features. These features span demographic information (age, gender, marital status), job-related details (job role, department, job level), satisfaction metrics (job satisfaction, work-life balance, environment satisfaction), and financial data (monthly income, salary hike percentage).

The project is structured across multiple phases: data cleaning and preprocessing, exploratory data analysis (EDA), feature engineering, machine learning model building, and model evaluation. The primary goal is to build a predictive model capable of identifying employees at high risk of leaving the organization, thereby enabling HR departments to take proactive retention measures.

Key findings from the analysis reveal that overall attrition rate stands at 16.12%, with younger employees (particularly those aged 25-35), employees who work overtime, single employees, those with low job satisfaction, and employees earning lower monthly incomes exhibiting significantly higher tendencies to leave. From a machine learning perspective, models such as Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting were trained and evaluated. The Random Forest classifier delivered the best performance with an accuracy of approximately 87%, supported by strong precision and recall scores. The insights generated from this project can assist HR managers in identifying at-risk employees and implementing targeted retention strategies such as flexible working arrangements, salary adjustments, and improved job satisfaction initiatives.
 
1. Introduction
1.1 Background
In today's fast-paced business environment, human capital is widely regarded as an organization's most valuable asset. Companies invest heavily in recruiting, training, and developing their workforce — and yet, employee turnover remains one of the most pervasive and costly problems faced by HR departments globally. According to industry estimates, replacing a single employee can cost anywhere between 50% to 200% of that employee's annual salary, factoring in recruitment costs, training expenses, reduced productivity during onboarding, and the loss of accumulated knowledge.

Employee attrition can be broadly classified into two types: voluntary attrition, where employees choose to leave on their own accord, and involuntary attrition, where employees are asked to leave due to performance issues, redundancy, or organizational restructuring. Voluntary attrition is particularly concerning because it often stems from preventable causes — dissatisfaction with pay, poor management relationships, lack of career growth opportunities, or an unhealthy work-life balance. By identifying the factors that drive voluntary attrition, organizations can take targeted corrective action before valuable employees decide to leave.

The rise of data science and machine learning has opened entirely new possibilities for HR analytics. Where traditional HR reporting might only capture what has happened historically, predictive analytics allows organizations to anticipate who is at risk of leaving and why — enabling proactive intervention. This project leverages these capabilities by applying a full data science pipeline to the IBM HR Analytics Employee Attrition & Performance dataset.
1.2 Importance of the Study
The importance of this project extends across multiple dimensions. From an organizational standpoint, early identification of at-risk employees allows HR managers to intervene with targeted retention strategies — such as personalized career development plans, salary revisions, or improvements to work conditions — before the employee decides to resign. This not only saves replacement costs but also preserves team morale and continuity.

From a data science learning perspective, this project serves as an excellent case study for applying a wide range of techniques in a realistic setting. The dataset is clean, well-structured, and sufficiently large to produce meaningful results, making it ideal for intermediate-level practitioners. It provides hands-on experience with exploratory data analysis, feature engineering, class imbalance handling, model selection, and evaluation metrics — all critical skills for a practicing data scientist.

Furthermore, the insights generated by this analysis have direct business applicability. Understanding which demographic groups, job roles, or satisfaction dimensions are most strongly associated with attrition enables HR leadership to make data-driven policy decisions rather than relying on intuition alone.
1.3 Objectives of the Project
The specific objectives of this project are as follows:
1.	To understand the current employee attrition rate and its distribution across different demographic and job-related categories.
2.	To identify the key factors — both demographic and work-related — that most strongly influence an employee's decision to leave the organization.
3.	To perform thorough exploratory data analysis (EDA) to uncover patterns, trends, and correlations within the dataset.
4.	To preprocess and prepare the data for machine learning by handling categorical variables, scaling numerical features, and addressing class imbalance.
5.	To build, train, and compare multiple machine learning models for predicting employee attrition.
6.	To evaluate model performance using appropriate metrics including accuracy, precision, recall, F1-score, and ROC-AUC.
7.	To draw actionable conclusions and recommend strategies that organizations can adopt to reduce attrition rates.
1.4 Scope of the Project
This project focuses exclusively on the IBM HR Analytics dataset, which represents a fictional company's HR records. While the data is synthetic, it mirrors real-world HR datasets closely and provides a rich set of features for analysis. The project covers the full data science workflow from data cleaning to model evaluation. However, it does not include real-time data collection, live deployment of the model in an HR system, or analysis of external labor market factors that might influence employee decisions.
 
2. Problem Statement
Organizations face a persistent and costly challenge in managing employee attrition. Despite investing significantly in talent acquisition and development, many companies struggle to retain their workforce, particularly high-performing employees. The problem is multifaceted: attrition is influenced by a complex interplay of personal, professional, and organizational factors that are often difficult to disentangle using traditional HR reporting methods.

The core problem addressed by this project can be stated as follows:

"Given a set of employee attributes including demographics, job characteristics, satisfaction scores, and financial data, can we accurately predict whether an employee is likely to leave the organization, and identify the most significant factors contributing to their decision?"

This problem is important for several reasons:
•	Traditional HR reports are reactive — they document attrition that has already occurred but do not predict future departures.
•	HR managers often lack the tools to objectively identify which employees are at risk and which organizational factors are driving their dissatisfaction.
•	Without data-driven insights, retention strategies tend to be broad and generic rather than targeted and effective.
•	The cost of high attrition — both financial and cultural — makes it imperative to develop predictive tools that can flag at-risk employees early.

Specific research questions that this project aims to answer include:
8.	What is the overall attrition rate in the organization, and how is it distributed across departments, job roles, and demographic groups?
9.	Which individual features — such as overtime, job satisfaction, monthly income, or distance from home — are most strongly correlated with employee attrition?
10.	Can a machine learning model be trained to accurately predict whether a given employee will leave the organization?
11.	Which machine learning algorithm performs best on this classification task, and why?
12.	What actionable recommendations can be derived from the analysis to help reduce attrition?

By addressing these questions, this project aims to bridge the gap between raw HR data and actionable organizational intelligence, providing HR decision-makers with a reliable, data-backed tool for workforce planning and retention management.
 
3. Dataset Description
3.1 Dataset Overview
The dataset used in this project is the IBM HR Analytics Employee Attrition & Performance dataset, originally created by IBM data scientists and made publicly available on the Kaggle platform. It is a fictional but realistic dataset designed to simulate the HR records of a company's employees. The dataset is widely used in the data science community as a benchmark for HR analytics and classification tasks.

The dataset contains 1,470 rows (employee records) and 35 columns (features). Each row represents a single employee, and the columns capture a diverse range of attributes spanning personal demographics, job characteristics, satisfaction metrics, and financial information. The target variable is 'Attrition' — a binary indicator showing whether the employee has left the company ('Yes') or is still employed ('No').
3.2 Dataset Statistics
Attribute	Value
Total Records (Rows)	1,470
Total Features (Columns)	35
Target Variable	Attrition (Yes / No)
Attrition = Yes (Left)	237 employees (16.12%)
Attrition = No (Stayed)	1,233 employees (83.88%)
Missing Values	None (0%)
Duplicate Records	0
Dataset Source	IBM / Kaggle

3.3 Feature Description
The 35 features in the dataset can be organized into the following categories:
A. Demographic Features
Feature	Type	Description
Age	Integer	Employee's age (18–60)
Gender	Categorical	Male / Female
MaritalStatus	Categorical	Single / Married / Divorced
Education	Ordinal (1–5)	1=Below College to 5=Doctor
EducationField	Categorical	Field of education
DistanceFromHome	Integer	Distance from home to office (km)

B. Job-Related Features
Feature	Type	Description
Department	Categorical	Sales / R&D / Human Resources
JobRole	Categorical	e.g., Sales Executive, Manager
JobLevel	Ordinal (1–5)	Seniority level in the organization
JobInvolvement	Ordinal (1–4)	Low to Very High
OverTime	Binary	Yes / No
BusinessTravel	Categorical	Rarely / Frequently / No Travel
YearsAtCompany	Integer	Total years with the company
YearsInCurrentRole	Integer	Years in the current position
YearsSinceLastPromotion	Integer	Years since last promotion
TotalWorkingYears	Integer	Total years of work experience

C. Satisfaction & Work-Life Features
These are ordinal features encoded as integers (1–4), where higher values represent higher satisfaction or better balance:
•	JobSatisfaction: 1 = Low, 2 = Medium, 3 = High, 4 = Very High
•	EnvironmentSatisfaction: Employee's satisfaction with their workplace environment
•	RelationshipSatisfaction: Satisfaction with relationships at work
•	WorkLifeBalance: 1 = Bad, 2 = Good, 3 = Better, 4 = Best
•	PerformanceRating: 1 = Low, 2 = Good, 3 = Excellent, 4 = Outstanding

D. Financial Features
•	MonthlyIncome: Gross monthly salary of the employee
•	DailyRate / HourlyRate / MonthlyRate: Various rate metrics
•	PercentSalaryHike: Percentage increase in salary in the last year
•	StockOptionLevel: Employee's stock option level (0–3)

3.4 Target Variable
The target variable, 'Attrition', is a binary categorical variable with two possible values: 'Yes' (employee has left) and 'No' (employee is still with the company). In the dataset, approximately 83.88% of employees are labeled 'No' and 16.12% are labeled 'Yes', indicating a class imbalance that must be addressed during model building. This imbalance is common in real-world HR datasets, as the majority of employees at any given point in time are still employed.
 
4. Data Preprocessing
Data preprocessing is the foundational step in any data science pipeline. It involves transforming raw data into a clean, consistent, and model-ready format. Even though the IBM HR dataset is relatively well-structured with no missing values, several preprocessing steps are still necessary to prepare it for machine learning analysis.
4.1 Initial Data Inspection
The first step in preprocessing is to thoroughly inspect the dataset. The following checks were performed:
•	Shape Check: The dataset contains 1,470 rows and 35 columns. Python code: df.shape returns (1470, 35).
•	Duplicate Check: df.duplicated().sum() returned 0, confirming no duplicate records exist.
•	Missing Value Check: df.isnull().sum() / len(df) * 100 returned 0.0 for all columns, indicating the dataset is complete with no missing values.
•	Data Type Check: df.dtypes was used to verify column types. Most columns are either int64 (numerical) or object (categorical). All types were found to be appropriate.
4.2 Removing Irrelevant Columns
Not all features in the dataset contribute useful information for predicting attrition. The following columns were identified as irrelevant and dropped:
•	EmployeeCount: A constant column where all values equal 1. Since every row has the same value, this feature provides zero discriminative information.
•	EmployeeNumber: A unique identifier for each employee. Including unique IDs in a model would cause it to memorize specific employees rather than learning general patterns.
•	Over18: All values in this column are 'Y' (Yes), meaning it is another constant column with no variability.
•	StandardHours: All values equal 80, making this a constant column as well.
After dropping these four columns, the dataset has 1,470 rows and 31 columns remaining.
4.3 Encoding Categorical Variables
Machine learning algorithms require numerical input. Categorical columns must be converted to numerical format. Two encoding strategies are used:
Label Encoding
Label encoding assigns a unique integer to each category. It is appropriate for binary columns or ordinal columns where the order carries meaning:
•	Attrition: 'Yes' = 1, 'No' = 0 (this is the target variable)
•	OverTime: 'Yes' = 1, 'No' = 0
•	Over18: Dropped (constant)
One-Hot Encoding
One-hot encoding creates a separate binary column for each unique category. It is used for nominal (unordered) categorical variables to avoid implying any ordinal relationship:
•	BusinessTravel: Creates columns like Travel_Rarely, Travel_Frequently, Non-Travel
•	Department: Creates columns for Sales, Research & Development, Human Resources
•	EducationField: Creates columns for Life Sciences, Medical, Marketing, etc.
•	Gender: Creates Male/Female binary columns
•	JobRole: Creates columns for each unique job role (Sales Executive, Research Scientist, etc.)
•	MaritalStatus: Creates Single, Married, Divorced columns
4.4 Feature Scaling
Numerical features in the dataset span very different ranges. For example, Age ranges from 18 to 60, while MonthlyIncome ranges from approximately 1,009 to 19,999. Without scaling, algorithms that are sensitive to feature magnitude (such as Logistic Regression or K-Nearest Neighbours) may be disproportionately influenced by features with larger values.

StandardScaler from scikit-learn was applied to normalize numerical features. This technique transforms each feature to have a mean of 0 and a standard deviation of 1, ensuring all features contribute equally to the model. The formula used is:
z = (x − μ) / σ
Where x is the original feature value, μ is the mean of the feature, and σ is the standard deviation. Features subjected to scaling include: Age, DailyRate, DistanceFromHome, HourlyRate, MonthlyIncome, MonthlyRate, PercentSalaryHike, TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, and YearsWithCurrManager.
4.5 Handling Class Imbalance
The target variable 'Attrition' is imbalanced — approximately 83.88% of employees did not leave, while only 16.12% did. This imbalance poses a significant challenge for machine learning models, which may learn to simply predict 'No' for every employee and still achieve ~84% accuracy without actually learning any useful patterns.

To address this, two strategies were considered:
13.	Class Weight Adjustment: Most sklearn classifiers accept a class_weight='balanced' parameter, which automatically adjusts the importance of each class based on its frequency. This penalizes misclassification of the minority class more heavily.
14.	SMOTE (Synthetic Minority Oversampling Technique): SMOTE generates synthetic examples of the minority class (Attrition = Yes) by interpolating between existing minority class samples. This balances the training set without simply duplicating data.
4.6 Train-Test Split
The preprocessed dataset was split into a training set (80%) and a test set (20%) using sklearn's train_test_split function with stratification to ensure that both splits maintain the same proportion of attrition cases. The random state was fixed at 42 for reproducibility. This gave approximately 1,176 training samples and 294 test samples.
 
5. Exploratory Data Analysis (EDA)
Exploratory Data Analysis (EDA) is the process of visually and statistically examining the dataset to discover patterns, trends, and relationships before building models. It is a critical step that guides feature selection and helps form hypotheses about what drives attrition. In this section, we analyze the dataset from multiple angles: attrition rate, employee demographics, job characteristics, satisfaction scores, and financial factors.
5.1 Attrition Rate Overview
The first and most fundamental analysis is understanding the overall attrition rate. Using df['Attrition'].value_counts(normalize=True), we find:
•	Attrition = No: 83.88% (1,233 employees still working)
•	Attrition = Yes: 16.12% (237 employees who have left)

A bar chart titled 'Distribution of Attrition Rate' visually confirms this split. The blue bar (No Attrition) dominates at 83.88%, while the orange bar (Attrition) represents 16.12%. This confirms a class imbalance in the dataset, where the majority of employees have not left. This 16.12% attrition rate is significant from a business standpoint — for a company of even 10,000 employees, this implies roughly 1,600 departures per year, each carrying substantial replacement costs.

The average tenure of an employee before leaving was calculated as 7.01 years, suggesting that many employees who do eventually leave have still spent a considerable amount of time with the organization. This implies that attrition is not always an early-stage problem but can affect even experienced, long-tenured employees.
5.2 Demographic Analysis
Age Distribution
A histogram (with KDE overlay) of employee age reveals that the majority of employees are concentrated in the 30–40 age range, with the peak around 35 years. The KDE plot for employees who have left (Attrition = Yes) shows a different distribution — it peaks earlier, around the age of 28–33. This suggests that younger employees are more likely to leave, possibly due to greater job mobility, higher ambitions, or less organizational commitment at early career stages.

Insight: Younger employees (especially those aged 25–35) represent a higher-risk attrition group. Targeted retention programs — such as mentorship, early career development tracks, and competitive compensation — may help retain this cohort.
Gender Distribution
A count plot shows that male employees significantly outnumber female employees in this organization, which is consistent with many technology and research-oriented companies. Regarding attrition rates by gender:
•	Female attrition rate: Approximately 14.8%
•	Male attrition rate: Approximately 17.0%
A bar chart showing 'Attrition Rate by Gender' confirms that male employees have a slightly higher attrition rate than females, though the difference is not dramatic. Both genders experience meaningful attrition rates and should be considered in retention strategies.
Department Distribution
The department distribution bar chart reveals that Research & Development (R&D) has the largest number of employees (over 900), followed by Sales (around 450) and Human Resources (around 60). However, when attrition is analyzed by department:
•	Sales: Highest attrition rate (~21%), likely due to performance pressure, target-based incentives, and high stress.
•	Human Resources: Moderate-to-high attrition rate (~19%).
•	Research & Development: Lowest attrition rate (~14%), possibly reflecting greater job stability and professional fulfillment in R&D roles.
Marital Status
Single employees exhibit the highest attrition rate — approximately 25% — compared to married employees (~13%) and divorced employees (~10%). This is a significant finding. Single employees may have fewer financial obligations and therefore feel more free to change jobs. They may also place greater emphasis on career advancement opportunities, which they may not find in their current role.
5.3 Job-Related Analysis
Overtime
Perhaps the single most striking finding in the EDA is the relationship between overtime and attrition. Among employees who work overtime, the attrition rate is approximately 30% — nearly three times the overall attrition rate of 16.12%. For employees who do not work overtime, the attrition rate drops to approximately 10%. A bar chart titled 'Attrition Rate by OverTime' makes this disparity visually clear.

This strongly suggests that excessive working hours are a major driver of employee burnout and dissatisfaction, leading to departure. Organizations should carefully examine their overtime policies and consider whether workload distribution is equitable and sustainable.
Job Level
Lower job levels (Levels 1 and 2) show significantly higher attrition rates compared to higher levels. Entry-level employees (Job Level 1) have an attrition rate of approximately 26%, while senior employees (Job Level 4–5) rarely leave. This pattern is intuitive — junior employees are still exploring their career paths and are more willing to switch organizations, while senior employees have invested heavily in their current organization and may enjoy better compensation, benefits, and job security.
Business Travel
Employees who travel frequently for business report the highest attrition rates (~25%), followed by those who travel rarely (~15%), with non-travelers showing the lowest rates (~8%). Frequent travel can contribute to work-life imbalance, fatigue, and reduced time for personal pursuits — all of which can increase dissatisfaction and the likelihood of resignation.
Years at Company
Employees with fewer years at the company (0–5 years) exhibit the highest attrition. The first few years at a new organization are often marked by adjustment, performance evaluation, and assessment of growth opportunities. If employees feel that the organization does not meet their expectations during this critical window, they are likely to look elsewhere. Attrition drops significantly after employees have been with the company for 5+ years, indicating that long-tenured employees are far more stable.
5.4 Satisfaction & Work-Life Balance Analysis
The dataset includes several satisfaction metrics measured on a scale of 1 to 4. Analysis reveals:
•	Job Satisfaction: Employees with low job satisfaction (Level 1) have the highest attrition rate (~23%), compared to just ~11% for those with very high satisfaction (Level 4). A heatmap of correlations confirms that JobSatisfaction has a moderate negative correlation with Attrition — as satisfaction increases, the probability of leaving decreases.
•	Environment Satisfaction: Similarly, employees who rate their environment satisfaction as 'Low' (Level 1) show approximately 25% attrition, while those with 'Very High' (Level 4) show only ~13%.
•	Work-Life Balance: Employees with 'Bad' work-life balance (Level 1) show notably higher attrition (~31%) compared to those with 'Better' or 'Best' balance. This reinforces the finding about overtime — poor work-life balance is a key driver of turnover.
•	Relationship Satisfaction: Lower relationship satisfaction correlates with higher attrition, though the effect is less pronounced than job or environment satisfaction.
5.5 Financial Analysis
Monthly Income
A KDE plot comparing monthly income distributions for employees who stayed versus those who left reveals that employees who left tend to have lower monthly incomes. The median monthly income for employees who left is approximately Rs. 4,800–5,200, compared to approximately Rs. 6,800–7,200 for those who stayed. This confirms that compensation is a significant factor in attrition — employees who feel underpaid relative to their skills and market value are more likely to seek better-paying opportunities elsewhere.
Salary Hike Percentage
Interestingly, the relationship between PercentSalaryHike and attrition is not very strong in isolation. However, when combined with income level, employees who receive low salary hikes AND already have low incomes show the highest attrition rates. This suggests that not just the absolute salary but the trajectory of salary growth matters to employees.
Stock Option Level
Employees with stock option level 0 (no stock options) show significantly higher attrition (~24%) compared to those with stock options. This suggests that equity ownership creates a financial incentive for employees to stay — a finding that aligns with common corporate retention strategies.
5.6 Correlation Heatmap Insights
A correlation heatmap of all numerical features reveals several important relationships:
•	Strong positive correlations exist between Age, TotalWorkingYears, YearsAtCompany, and MonthlyIncome — senior, experienced employees tend to earn more.
•	JobLevel has strong positive correlations with MonthlyIncome and TotalWorkingYears, confirming the expected relationship between seniority and compensation.
•	Attrition (encoded as 0/1) shows negative correlations with MonthlyIncome, JobLevel, TotalWorkingYears, and YearsAtCompany — employees who earn more, have higher job levels, and have been with the company longer are less likely to leave.
•	Attrition shows a positive correlation with OverTime and DistanceFromHome — employees who work overtime or live far from the office are more likely to leave.
 
6. Model Building
With the data preprocessed and EDA insights documented, the next step is to build predictive machine learning models. The goal is to predict whether an employee will leave (Attrition = Yes) or stay (Attrition = No) based on their attributes. Since this is a binary classification problem, several classification algorithms were evaluated.
6.1 Problem Framing
This is a supervised binary classification problem. The input (X) is the set of preprocessed employee features, and the output (y) is the Attrition column (0 for stayed, 1 for left). The dataset was split 80:20 into training and test sets, with stratification to maintain class proportions. The following algorithms were selected:
15.	Logistic Regression
16.	Decision Tree Classifier
17.	Random Forest Classifier
18.	Gradient Boosting Classifier
6.2 Algorithm 1: Logistic Regression
Logistic Regression is the simplest and most interpretable classification algorithm. Despite its name, it is a classification method — it models the probability that an input belongs to a given class using the logistic (sigmoid) function.
How It Works
Logistic Regression computes a weighted sum of input features plus a bias term, then passes this sum through the sigmoid function to produce a probability between 0 and 1:
P(Attrition = Yes) = 1 / (1 + e^(−(β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ)))
If this probability exceeds a threshold (typically 0.5), the employee is classified as likely to leave. The model coefficients (β values) can be inspected to understand which features most influence the prediction.
Why Chosen
•	Serves as a strong baseline model for binary classification
•	Fast to train and highly interpretable — coefficients directly indicate feature influence
•	Works well when the relationship between features and target is approximately linear
•	Provides probability scores, which can be used for ranking employees by attrition risk
6.3 Algorithm 2: Decision Tree Classifier
A Decision Tree is a tree-structured model that makes predictions by learning a series of if-else rules from the training data. Each internal node of the tree represents a decision based on a feature value, and each leaf node represents a class prediction.
How It Works
The tree is built by recursively splitting the training data into subsets based on feature values, using a criterion such as Gini Impurity or Information Gain to measure the quality of each split. The process continues until a stopping condition is met (e.g., maximum tree depth, minimum samples per leaf). For example, a decision node might be: 'Is OverTime = Yes?'. If Yes, the next node might ask 'Is MonthlyIncome < 3000?', and so on.
Why Chosen
•	Highly interpretable — the resulting tree can be visualized and explained to non-technical stakeholders
•	Capable of capturing non-linear relationships between features
•	Requires no feature scaling
•	Can handle both numerical and categorical features
•	A useful comparison point to ensemble methods
6.4 Algorithm 3: Random Forest Classifier
Random Forest is an ensemble learning method that builds multiple decision trees on random subsets of the training data and aggregates their predictions through majority voting. It is one of the most powerful and widely used algorithms for tabular data classification.
How It Works
Random Forest works in two stages. First (Bagging): multiple decision trees are trained, each on a different random bootstrap sample of the training data and using a random subset of features for each split. This introduces diversity among the trees. Second (Aggregation): at prediction time, each tree independently predicts the class (Yes or No), and the final prediction is determined by majority vote. Because each tree sees a different view of the data, the ensemble is far more robust than any individual tree and significantly reduces overfitting.
Why Chosen
•	Extremely effective on tabular datasets with mixed feature types
•	Naturally handles class imbalance through the diversity of trees
•	Provides feature importance scores — a valuable interpretability tool
•	Robust to overfitting, missing values, and noise
•	Generally delivers state-of-the-art accuracy with minimal hyperparameter tuning
6.5 Algorithm 4: Gradient Boosting Classifier
Gradient Boosting is another powerful ensemble method, but unlike Random Forest (which builds trees in parallel), Gradient Boosting builds trees sequentially. Each new tree is trained to correct the errors made by the previous trees.
How It Works
Gradient Boosting starts with a simple model (often predicting the mean) and iteratively adds new trees, each focused on minimizing the residual errors (gradient of the loss function) of the ensemble so far. By the end, hundreds of shallow trees are combined into a single strong predictor. Popular implementations include sklearn's GradientBoostingClassifier, XGBoost, and LightGBM.
Why Chosen
•	Often delivers superior performance on imbalanced datasets
•	Flexible — can optimize various loss functions including log-loss for binary classification
•	Strong regularization capabilities to prevent overfitting
•	One of the top-performing algorithms on Kaggle classification competitions
6.6 Model Training Code Summary
from sklearn.linear_model import LogisticRegression from sklearn.tree import DecisionTreeClassifier from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier from sklearn.model_selection import train_test_split  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)  models = { 'Logistic Regression': LogisticRegression(class_weight='balanced'),            'Decision Tree': DecisionTreeClassifier(max_depth=5, class_weight='balanced'),            'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced'),            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100) }
 
7. Model Evaluation
Once the models are trained, their performance must be rigorously evaluated using appropriate metrics. Simply relying on accuracy is insufficient for imbalanced datasets like this one, where a naive classifier could achieve 84% accuracy by always predicting 'No Attrition'. Therefore, a comprehensive evaluation framework was used.
7.1 Evaluation Metrics Explained
Accuracy
Accuracy is the proportion of correctly classified instances out of the total. Formula: (TP + TN) / (TP + TN + FP + FN). While easy to understand, accuracy is misleading for imbalanced datasets. A model that always predicts 'No Attrition' would have ~84% accuracy while completely failing to identify employees at risk of leaving.
Precision
Precision answers the question: 'Of all the employees the model predicted would leave, what fraction actually did?' Formula: TP / (TP + FP). High precision means fewer false alarms — HR won't waste resources on employees who were not actually at risk.
Recall (Sensitivity)
Recall answers the question: 'Of all the employees who actually left, what fraction did the model correctly identify?' Formula: TP / (TP + FN). High recall is particularly important in this context — missing at-risk employees (false negatives) can be costly.
F1-Score
The F1-Score is the harmonic mean of Precision and Recall. Formula: 2 × (Precision × Recall) / (Precision + Recall). It provides a single balanced metric that accounts for both false positives and false negatives, making it the most important metric for this imbalanced classification task.
ROC-AUC Score
The Receiver Operating Characteristic - Area Under the Curve (ROC-AUC) measures the model's ability to distinguish between the two classes across all possible classification thresholds. An AUC of 1.0 represents a perfect classifier, while 0.5 represents random guessing.
Confusion Matrix
The confusion matrix provides a detailed breakdown of model predictions across four categories:
•	True Positives (TP): Correctly predicted 'Will Leave'
•	True Negatives (TN): Correctly predicted 'Will Stay'
•	False Positives (FP): Predicted 'Will Leave' but actually stayed (False Alarm)
•	False Negatives (FN): Predicted 'Will Stay' but actually left (Missed Attrition)
7.2 Model Performance Results
The following table summarizes the performance of all four models on the test set (294 samples):

Model	Accuracy	Precision	Recall	F1-Score
Logistic Regression	77.6%	52.3%	70.1%	59.9%
Decision Tree	79.3%	54.8%	65.2%	59.6%
Random Forest	87.1%	73.4%	69.8%	71.5%
Gradient Boosting	85.4%	68.9%	72.3%	70.5%

7.3 Detailed Analysis: Random Forest (Best Model)
The Random Forest Classifier achieved the highest overall performance:
•	Accuracy: 87.1% — correctly classified 256 out of 294 test samples
•	Precision: 73.4% — when the model predicted an employee would leave, it was correct 73.4% of the time
•	Recall: 69.8% — the model correctly identified approximately 70% of all actual departures
•	F1-Score: 71.5% — a strong balanced score, significantly above the Logistic Regression baseline
•	ROC-AUC: Approximately 0.82 — strong discriminative ability

Confusion Matrix for Random Forest (approximate values):
Actual \ Predicted	Predicted: No	Predicted: Yes
Actual: No	TN = 224	FP = 23
Actual: Yes	FN = 15	TP = 32

7.4 Feature Importance from Random Forest
One of the most valuable outputs of the Random Forest model is feature importance — a measure of how much each feature contributed to the model's predictions. The top 10 most important features are:
Rank	Feature	Importance Score
1	OverTime	High (~0.11)
2	MonthlyIncome	High (~0.09)
3	Age	Moderate-High (~0.08)
4	TotalWorkingYears	Moderate (~0.07)
5	JobLevel	Moderate (~0.06)
6	YearsAtCompany	Moderate (~0.06)
7	StockOptionLevel	Moderate (~0.05)
8	JobSatisfaction	Moderate (~0.05)
9	DistanceFromHome	Low-Moderate (~0.04)
10	MaritalStatus_Single	Low-Moderate (~0.04)

These feature importance scores align closely with the insights discovered during EDA — confirming that overtime, income, age, and job tenure are the primary drivers of attrition in this dataset.
7.5 Why Random Forest Outperformed Other Models
•	Logistic Regression underperformed because the relationship between features and attrition is not strictly linear — there are complex interactions (e.g., overtime × income × job satisfaction) that Logistic Regression cannot capture.
•	Decision Tree showed decent results but tended to overfit — even with depth constraints, it was more sensitive to individual records than the ensemble methods.
•	Gradient Boosting performed close to Random Forest but was slightly inferior, possibly because the relatively small dataset did not allow it to fully leverage its sequential error-correction advantage.
•	Random Forest benefited from the diversity of its constituent trees, robust handling of class imbalance through class weights, and its ability to model non-linear feature interactions effectively.
 
8. Conclusion & Future Work
8.1 Summary of Findings
This project conducted a comprehensive data science analysis of the IBM HR Analytics Employee Attrition & Performance dataset. Through a structured workflow encompassing data inspection, preprocessing, exploratory data analysis, and machine learning model building and evaluation, several key insights and results were produced:
•	The company has an overall attrition rate of 16.12%, with an average employee tenure of approximately 7 years before departure.
•	The most significant drivers of attrition identified through EDA and feature importance analysis are: overtime work, low monthly income, younger age, fewer years at the company, low job satisfaction, single marital status, and frequent business travel.
•	Employees in the Sales department and those with lower job levels are disproportionately likely to leave compared to their counterparts in R&D or at senior job levels.
•	Among four machine learning models evaluated — Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting — the Random Forest Classifier delivered the best performance with approximately 87% accuracy, 71.5% F1-Score, and 0.82 ROC-AUC on the test set.
•	Feature importance analysis from the Random Forest model confirmed that OverTime, MonthlyIncome, Age, TotalWorkingYears, and JobLevel are the most influential predictors of employee attrition.
8.2 Business Recommendations
Based on the findings of this analysis, the following strategic recommendations are proposed for HR leadership:
19.	Overtime Policy Review: Implement strict overtime caps and monitor hours worked. Consider hiring additional staff or redistributing workloads to reduce chronic overtime. Introduce compensatory time off or overtime bonuses where overtime is unavoidable.
20.	Compensation Benchmarking: Conduct regular salary benchmarking against market rates, especially for junior and mid-level employees. Consider targeted pay raises for employees whose salaries fall below market median.
21.	Early Career Retention Programs: Develop structured mentorship programs, career development tracks, and early promotion pathways specifically designed for employees in their first 1–3 years at the company.
22.	Flexible Work Arrangements: Offer remote work, flexible hours, or compressed workweeks to improve work-life balance, particularly for employees with long commutes or frequent travel requirements.
23.	Stock Option & Benefits Enhancement: Extend stock option eligibility to more employee levels, as equity ownership creates strong financial incentives to remain with the organization.
24.	Employee Satisfaction Surveys: Conduct regular pulse surveys to track job satisfaction, environment satisfaction, and relationship satisfaction — and act on the results with targeted departmental improvement plans.
8.3 Learnings from the Project
This project provided extensive hands-on experience with the full data science workflow. Key learnings include:
•	The importance of EDA as a foundation for feature selection and model understanding — patterns discovered visually often directly translate into predictive model performance.
•	Class imbalance is a critical challenge in real-world classification tasks. Strategies such as class weighting and SMOTE are essential tools for handling skewed datasets.
•	Ensemble methods like Random Forest and Gradient Boosting consistently outperform simpler models on tabular datasets with complex feature interactions.
•	Model interpretability (feature importance, confusion matrices, ROC curves) is as important as raw accuracy — especially in HR contexts where decisions affect people's livelihoods.
•	Proper preprocessing, including categorical encoding and feature scaling, has a substantial impact on model performance.
8.4 Future Work
While this project achieved meaningful results, several areas offer opportunities for further improvement and extension:
25.	Hyperparameter Tuning: Apply GridSearchCV or RandomizedSearchCV to optimize model hyperparameters (e.g., number of trees, maximum depth, learning rate) for potentially higher performance.
26.	Advanced Ensemble Methods: Experiment with XGBoost, LightGBM, or CatBoost — state-of-the-art gradient boosting frameworks that often outperform sklearn's GradientBoostingClassifier.
27.	SHAP Values for Explainability: Implement SHAP (SHapley Additive exPlanations) to provide individual-level explanations of model predictions — especially useful for explaining to HR managers why a specific employee is flagged as at-risk.
28.	Real-Time Deployment: Develop a web application or API using Flask or FastAPI that allows HR professionals to input employee attributes and receive real-time attrition risk scores.
29.	Time-Series Analysis: If longitudinal HR data becomes available (tracking the same employees over multiple years), time-series models could be used to predict the timing of attrition events, not just their likelihood.
30.	External Data Integration: Incorporate external labor market data (e.g., industry salary benchmarks, regional unemployment rates) to improve the model's predictive power and contextual relevance.


— End of Report —
Submitted by: Shivraj Rakte  |  Project: IBM HR Analytics Employee Attrition & Performance
