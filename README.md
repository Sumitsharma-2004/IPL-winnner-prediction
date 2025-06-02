IPL Winner Prediction

This project aims to predict the winner of the Indian Premier League (IPL) using historical IPL data and machine learning techniques. The model is trained using features such as team performance, player statistics, venue, toss result, and match conditions.

 Objective

To build a machine learning model that predicts the winner of the IPL 2025 season using previous years' data and various statistical features.

 Technologies & Tools Used

- Python
- Pandas, NumPy (Data Preprocessing)
- Scikit-learn (Model Building)
- Matplotlib, Seaborn (Data Visualization)
- Jupyter Notebook
- Google Colab (optional)
- Git & GitHub

 Features Considered

- Teams playing
- Venue
- Toss winner and decision
- Match winner
- Player performance
- Points table stats
- Head-to-head data

 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/ipl-winner-prediction.git
   cd ipl-winner-prediction
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the Jupyter notebook:
   ```bash
   jupyter notebook
   ```

 Model Performance

The model was trained using various classifiers like:
- Logistic Regression
- Random Forest
- Decision Tree
- Support Vector Machine (SVM)

The best accuracy was achieved using **Random Forest Classifier**.

 Dataset

- IPL match data from 2008 to 2023
- Dataset Source: [Kaggle](https://www.kaggle.com/) or official IPL stats (if manually collected)
- Preprocessed into CSV format for model training

 Outcome

The trained model predicts the most probable winner for IPL 2025 based on statistical trends and team performances. The final prediction is displayed with supporting metrics like prediction probability.

 Project Status

✅ Data Collection  
✅ Data Preprocessing  
✅ Exploratory Data Analysis  
✅ Model Training and Evaluation  
✅ Final Prediction  
📝 Report Submitted (Minor Project)

 Contributors

- Sumit Sharma

 License

This project is for educational purposes only. No commercial use intended.
