B1
PROBLEM FORMULATION

(a)The goal is to build a machine learning model that can predict the best promotion to deploy in a given store in a given month, such that the number of items sold is maximized.

Target Variable- Best Promotion
The promotion type that results in maximum items sold in the store for a month.
The values it can take -  (i)Flat Discount
                          (ii)BOGO (Buy-One-Get-One)
                          (iii)Free Gift with Purchase
                          (iv)Category-Specific Offer
                          (v)Loyalty Points Bonus

Candidate Input Features - The variables need to feed into the model to help it predict the right promotion:

Feature  
i. Store Location -  Urban/semi-urban/rural
ii. Items Sold - sales pattern of the store 
iii. Store Size - stores can support category Specific offers better
iv. Monthly Footfall - volume-driven promos like flat discount work better 
v. Competition Density - Numerical aggressive promos like BOGO needed
vi. Customer Demographics- Age group, income level affects promo
vii. Season Categorical Festive months may respond better to certain promos 


This is a Multi-Class Classification Problem.
Justification:

The target variable Best Promotion is categorical — it belongs to one of 5 fixed promotion types. Whenever the output is a category/class, it is a classification problem.
Since there are more than 2 possible output classes (5 promotions), it is specifically multi-class classification and not binary classification.
__________________________________________________________________________________________________________________________________________________________________________________________

(b) Why Items Sold is a More Reliable Target Variable Than Revenue

The Problem with Using Revenue: 

-> The company currently measures performance using total sales revenue. While revenue seems like a natural choice, it is actually unreliable for this problem because:
   Revenue = Price × Quantity Sold

-> Since the company is running promotions like flat discounts and BOGO, prices are already being reduced during the promotion period. This means revenue will naturally appear
   lower even when a promotion is working well and driving more customers to buy.
   
   For example: A store runs a 20% flat discount → prices drop → revenue drops → looks like the promotion failed
                But the same store sold 40% more items → the promotion actually worked great

-> Revenue is hiding the real impact of the promotion.

## Why Items Sold is Better

Items sold (sales volume) is a direct and clean measure because:

-> It is not affected by price changes or discounts
-> It directly answers the business question — "Did more people buy because of this promotion?"
-> It is fair to compare across all 50 stores regardless of their product pricing
-> It is consistent — 1 item sold is always 1 item sold, no matter what


## The Broader Principle: Target Variable Selection in Real-World ML

-> The target variable must measure what the business actually wants to optimise not what is most easily available in the data.


-> "A model is only as good as what it is trained to predict — choose a target that is clean, direct, and aligned with the real decision."
____________________________________________________________________________________________________________________________________________________________________________________________

(c) Global vs Segmented Modelling

Problem with One Global Model

-> A single model assumes all stores behave the same, which is not true.
-> Stores differ in location, footfall, and competition.

Because of this:

i. What works in urban stores may fail in rural ones
ii. The model learns an average pattern
iii. It can get biased toward majority store types
iv. Segmented Approach

-> Instead of one model, split stores into groups (urban, semi-urban, rural) based on similar characteristics.

-> Then train one model per segment so each model learns patterns specific to that group.

At prediction time, route each store to its respective model.

Why It’s Better? 
i. Captures store-specific behaviour
ii. Handles location differences
iii. Avoids bias
iv. Gives more accurate recommendations
____________________________________________________________________________________________________________________________________________________________________________________________

B2 DATA AND EDA STRATEGY

Preparing the Modelling Dataset from Four Tables

Before joining anything, I would first understand what each table contains:

Transactions → all purchase-level data (items sold, revenue, promotion used)
Store Attributes → store-level details like size, location,footfall, competition
Promotion Details → type of promotion, discount value, cost
Calendar → date-level info like weekends and festival days

-> I would start with the transactions table, since it is the most detailed (granular), and then bring in the other tables step by step:

-> I would use a left join because transactions is the base — I don’t want to lose any transaction records even if some extra information is missing.

Final Dataset 

After joining, I would aggregate it to:

-> One row = one store for one month

This is important because the business decision (promotion recommendation) is made monthly at store level.

*Aggregations Before Modelling

Once everything is joined, I would group the data by store and month and calculate:
**
Total items sold → SUM
Total revenue → SUM
Promotion used → most frequent (mode)
Footfall → average
Festival days → count (sum of flags)
Weekend days → count
Discount → maximum value
monthly_df = df.groupby(['Store_ID', 'Year', 'Month']).agg(
    Items_Sold     = ('Items_Sold', 'sum'),
    Revenue        = ('Revenue', 'sum'),
    Promotion_Used = ('Promotion_Type', lambda x: x.mode()[0]),
    Avg_Footfall   = ('Daily_Footfall', 'mean'),
    Festival_Days  = ('Is_Festival', 'sum'),
    Weekend_Days   = ('Is_Weekend', 'sum'),
    Max_Discount   = ('Discount_Value', 'max')
).reset_index()   **

Creating the Target Variable

After aggregation, I would define the target as:

-> Which promotion has highest items sold for each store-month

** best_promo = monthly_df.groupby(['Store_ID', 'Month']) \
    .apply(lambda x: x.loc[x['Items_Sold'].idxmax(), 'Promotion_Used']) **

This becomes what the model will learn to predict.
____________________________________________________________________________________________________________________________________________________________________________________________

(b) Exploratory Data Analysis Before Model Building

-> Before building any model, I would always do EDA to understand the data properly.
-> It helps in spotting issues, understanding patterns, and deciding which features are actually useful.

Analysis 1 - Items Sold by Promotion Type

By comparing how different promotions perform. A box plot or bar chart with promotion type vs items sold would help here.
To check:
-> Which promotion generally gives higher sales
-> Whether there is a lot of variation within the same promotion

Impact on modelling: If one promotion dominates, it can lead to class imbalance. If variation is high, it means store-level factors like footfall or location are important and should be included.

Analysis 2 - Monthly / Seasonal Trends

Looking at the trends over time using a line chart (month vs average items sold).

To check:

-> Do certain promotions work better in festive months?
-> Are there months where sales are consistently low or high?

Impact on modelling: If seasonality is clear, features like month or a festive flag become very important. We can also create a feature like Festive_Season to capture this pattern.

Analysis 3 - Promotion Performance by Location

A GROUPED BAR CHART to compare promotion performance across location types (urban, rural, etc.).

To check:

-> Does a promotion work better in certain locations?
-> Are some combinations consistently weak?

Impact on modelling: If location matters a lot, it becomes a key feature. We can also create interaction features combining location and promotion.

Analysis 4 -Correlation Between Numerical Features

Using heatmap to check how numerical features relate to items sold.

To check:

-> Which features have strong relationships with sales
-> Whether some features are highly correlated with each other

Impact on modelling:
Features with very low correlation can be dropped.
Highly correlated features (like footfall and store size) may cause redundancy, so we might keep only one.

Analysis 5- Target Variable Distribution

 I’d check how balanced the promotion types are using a bar chart.

-> Is one promotion appearing much more than others?
-> Are some promotions very rare?

Impact on modelling: If the data is imbalanced, we may need techniques like class weighting or SMOTE. It also affects metric choice — for example, using F1 score instead of accuracy.
____________________________________________________________________________________________________________________________________________________________________________________________

(c) The Problem
   
80% of transactions have no promotion, meaning the model will see "no promotion" as the default correct answer. This creates two issues:

-> The model becomes biased — it will predict "no promotion" for most stores and still show high accuracy
-> Rare promotion types get too few examples to learn from and get ignored

This is called the accuracy paradox — the model looks accurate but is completely useless for the actual business goal.

How to Fix It
1. Resample the data - Use SMOTE (Synthetic Minority Oversampling Technique) to generate synthetic examples for underrepresented promotion types so all classes are fairly represented.
2. Apply class weights - Set class_weight='balanced' in the model so it pays more attention to rare promotion classes during training. pythonRandomForestClassifier(class_weight='balanced')
3. Use the right metrics - Replace plain accuracy with F1 Score, Precision, and  these reveal how well the model performs on each promotion type individually.

____________________________________________________________________________________________________________________________________________________________________________________________



B3 MODEL EVALUATION AND DEPLOYMENT

(a) Train-Test Split for Store-Level Time Series Data

Since the data is monthly and spans 3 years, I would use a time-based split instead of a random split.

For example:

-> Training set → Month 1 to around Month 28
-> Test set → Month 29 to Month 36

This way, the model is trained only on past data and tested on future data, which matches how it will be used in real business scenarios.

i. Random Split is Inappropriate- Why?

-> A random split would mix past and future observations. Because of this, the model might indirectly learn patterns from future data, which leads to data leakage.

-> This gives artificially high accuracy during testing, but the model will perform poorly in real-world situations where future data is not available.

ii. Store-Level Consideration

-> Since there are 50 stores, I would also ensure that all stores are properly represented across the time split.
-> This helps the model learn patterns across different store types instead of being biased toward a few stores.

iii. Evaluation Metrics

* If the problem is forecasting :

-> MAE (Mean Absolute Error): Gives the average difference between predicted and actual values. Easy to interpret.

-> RMSE (Root Mean Squared Error): Penalizes large errors more, so it is useful when big mistakes are costly.

-> MAPE (Mean Absolute Percentage Error): Shows error in percentage terms, which helps compare performance across stores.

Interpretation:

Lower values indicate better performance. RMSE being much higher than MAE would indicate presence of large errors.

* If the problem is classification :

-> F1 Score: balances precision and recall
-> Precision: how many predicted promotions were actually correct
-> Recall: how many actual opportunities were correctly identified
-> Confusion Matrix: shows where the model is making mistakes

Interpretation:
High precision avoids wrong decisions, while high recall ensures important opportunities are not missed.
____________________________________________________________________________________________________________________________________________________________________________________________

(b)After training, the model recommends the Loyalty Points Bonus for Store 12 in December and the Flat Discount for Store 12 in March. Using the concept of feature importance, explain how you would investigate and communicate to the marketing team why the model makes different recommendations for the same store in different months.

The Business Question First

The marketing team is not really asking about the model or algorithm.
Their question is:
“Why does the same store get different promotion recommendations in different months?”

-> We use feature importance, because it helps explain why the model is making certain decisions.

-> Feature importance basically tells us which input factors influenced the model the most.

It is the model explaining its own reasoning.
For example -- if “month” or “season” comes out as highly important, it means the time of year is a key reason why Store 12 is getting different recommendations.

How I Would Investigate?

Step 1 - Get Feature Importance from the Model

importances = model.feature_importances_
feature_names = X_train.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False)


-This python code gives a ranked list of which features matter the most overall.

Step 2 - Compare Store 12 Across Months (December vs March)

-> Then I would take the actual inputs for Store 12 in both months and compare them side by side.

-> Some key differences might look like:

Season → Festive vs Off-season
Footfall → High vs Moderate
Competition → High vs Low
Previous promotion / sales patterns

- The features that change are usually the reason behind the different recommendations.

Step 3 - Link Changes to the Recommendation

December:
Festive season + high footfall + high competition
→ Model recommends something like loyalty points to retain customers
March: Off-season + lower footfall

→ Model recommends discounts to attract customers

The model is saying: "When customers are already coming in, reward them.  When they're not, attract them."

How I'd Explain This to the Marketing Team?

I wouldn't show anything in code instead I'd say something like:

"The reason Store 12 gets different promotions is mainly due to seasonality and customer footfall. In December, footfall is naturally high because of the festive season, so the focus is on retaining customers. In March, footfall drops, so the strategy shifts to attracting customers using discounts. The model has learned these patterns from past data across all stores."

*Why Feature Importance Matters

-> It builds trust — people are more likely to use the model if they understand it.
-> It helps catch issues — if something illogical shows up as important, we know something is wrong.
____________________________________________________________________________________________________________________________________________________________________________________________

(c)The trained model needs to generate recommendations at the start of every month for all 50 stores without being retrained each time. Describe the end-to-end deployment process: how you would save the model, how new monthly data would be prepared and fed in, and what monitoring you would put in place to detect when the model's performance has degraded and retraining is needed.

End-to-End Deployment of the Promotion Recommendation Model

Once the model is trained, the goal is to make sure it runs automatically every month for all 50 stores without manual effort.

This involves three things: saving the model, preparing new data, and monitoring its performance over time.

Stage 1 — Saving the Model

-After training, I would save the model so that it can be reused without retraining every time.
-Along with the model, I would also save:

-> Feature names and their order
-> Encoding mappings (for categorical variables)
-> Scaler/normalisation objects

This is important because new data must be processed in exactly the same way as the training data.

Stage 2 - Preparing Monthly Data

Every month, new store-level data comes in. Before using it, it needs to go through the same pipeline as training data.

i. Collect data : Gather updated values like footfall, competition, season, previous promotions, sales, etc. for all stores
ii. Clean the data : Handle missing values, Remove or check outliers, Make sure no unexpected categories appear
iii. Apply same preprocessin : Use the same encoders and scalers from training (don’t fit new ones)
iv. Run predictions
**new_data = prepare_monthly_data()
recommendations = model.predict(new_data)**
v. Generate output : Convert predictions into a simple table for the marketing team, with store ID, month, and recommended promotion.

Stage 3 - Monitoring the Model

Once deployed, the model won’t stay accurate forever, so monitoring is very important.

 I would track:

i. Prediction drift : If the model suddenly starts giving very similar recommendations for all stores, it could indicate an issue
ii. Data drift : Check if new data looks very different from training data (e.g., sudden changes in footfall or competition)
iii. Actual vs predicted performance : Compare whether the recommended promotions are actually improving sales
iv. Performance metric tracking (ex- F1 score) : Track it down every month
When to Retrain

 Retrain the model when:

-> Performance drops below a threshold
-> Data distribution changes significantly
-> New promotion types are introduced
-> Recommendation patterns change unexpectedly

Safe practice, retraining every 6 months helps keep the model updated.
____________________________________________________________________________________________________________________________________________________________________________________________

