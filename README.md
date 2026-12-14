# databricks-data-science-2026

What a difference 10 years makes!

10 years ago (2016) - this Spark-based data science assignment took me 1 month to complete (pre-AI, hand-coded): https://github.com/huang-pan/shift

Now in 2026, you can use an AI coding assistant to do something better / more comprehensive in a much shorter time. For example, the below (similar) data science notebook was created using Databricks Genie Code in *half a day*:

Final results -> right click -> open in new tab: https://github.com/huang-pan/databricks-data-science-2026/blob/main/Using%20the%20Databricks%20Data%20Science%20Agent.html
- Download the raw file: 'Using the Databricks Data Science Agent.html'
- then open the downloaded *Using the Databricks Data Science Agent.html* file on your local computer / browser

Source notebook: https://github.com/huang-pan/databricks-data-science-2026/blob/main/Using%20the%20Databricks%20Data%20Science%20Agent.ipynb
- Complete end to end data science notebook: exploratory data analysis, feature selection, auto-ML model building / evaluation / comparison / selection, hyper-parameter tuning, SHAP feature explanation, and final recommendations for the business

Snowflake has a similar way to do this through their Snowflake CoCo coding agent AutoML skill: https://www.linkedin.com/posts/flippingdata_snowflake-snowflake-streamlit-share-7511923559175397378-8Hi8/

If AI can do all of this, where does this leave the human? 
- The human needs to bring the judgement to ensure that the data science outputs are correct. This requires a background knowledge of all the underlying analytics, data science algorithms, etc. My experience with hand-coding the 2016 assignment above was essential to understanding the code & outputs of the AI generated 2026 notebook.
- The human needs to have an understanding of the architecture & features of the underlying data & AI platform (in this case Databricks) in order to put the data science model into production. And maintain the model using Machine Learning Operations (MLOps). The job function of the data scientist has expanded to include the arena of data & AI systems design: data scientist -> AI engineer
  - https://www.databricks.com/blog/build-end-end-ml-workflows-genie-code
- Example of agentic ML https://tech.instacart.com/agentic-machine-learning-modeling-at-instacart-fb3ecd295ee7
  - Instacart writes about integrating AI agents into its Griffin ML platform to autonomously generate, code, and evaluate machine learning hypotheses under human supervision. Instead of basic hyperparameter tuning, agents dynamically adapt strategies, test diverse model families, and compound small architectural improvements based on real-time evaluation feedback.
  - https://medium.com/pinterest-engineering/building-an-internal-data-science-agent-at-pinterest-fa90771b8dd4 Automating Data Science at Pinterest using agents
- https://tech.quince.com/ml-infra-that-doesnt-waste-your-time-how-we-serve-models-f586a166f7c7
- https://seattledataguy.substack.com/p/a-week-in-the-life-of-a-data-engineer
- For additional reference, see: https://github.com/huang-pan/modern-data-stack-2023/blob/main/Databricks%2C%20Spark.md
