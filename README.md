# Placement-Prediction-using-Logistic-Regression

This project uses Logistic Regression to predict student placement from CGPA and IQ. Data is cleaned, scaled, and split for training/testing. The model’s accuracy is evaluated, decision boundaries are visualized with mlxtend, and the trained model is saved as a pickle file for reuse.

## Prerequisites

Before running this project, ensure you have the following installed:

*   Python (>=3.6)
*   pip (Python package installer)

## Installation

1.  Clone the repository:

    ```bash
    git clone https://github.com/<your_username>/Placement-Prediction-using-Logistic-Regression.git
    cd Placement-Prediction-using-Logistic-Regression
    ```

    (Replace `<your_username>` with your GitHub username.)

2.  Install the required Python packages:

    ```bash
    pip install numpy pandas scikit-learn matplotlib mlxtend ipywidgets
    ```

## Project Structure

The project consists of the following files:

*   `mlproject.ipynb`: Jupyter Notebook containing the main code for data loading, preprocessing, model training, evaluation, and visualization.
*   `placement.csv`: Dataset file containing CGPA, IQ, and placement status.
*   `model.pkl`: Trained Logistic Regression model saved as a pickle file.
*   `README.md`: This file, providing an overview of the project.

## Usage

1.  **Run the Jupyter Notebook:**

    *   Start Jupyter Notebook:

        ```bash
        jupyter notebook mlproject.ipynb
        ```

    *   This will open the notebook in your web browser.
    *   Run each cell in the notebook sequentially to execute the code.

2.  **Code Explanation:**

    *   **Import Libraries:** The notebook starts by importing necessary libraries:

        ```python
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        from mlxtend.plotting import plot_decision_regions
        import pickle
        ```

    *   **Load and Preprocess Data:** The code loads the data from `placement.csv`, removes the first column, and scales the CGPA and IQ features using `StandardScaler`.

        ```python
        df = pd.read_csv('placement.csv')
        df = df.iloc[:,1:]
        X = df[['cgpa', 'iq']]
        y = df['placement']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        ```

    *   **Train Logistic Regression Model:** A logistic regression model is trained using the training data.

        ```python
        model = LogisticRegression()
        model.fit(X_train, y_train)
        ```

    *   **Make Predictions and Evaluate:** The model makes predictions on the test set, and the accuracy is calculated.

        ```python
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy}")
        ```

    *   **Visualize Decision Boundaries:** The decision boundaries of the model are visualized using `plot_decision_regions` from the `mlxtend` library.

        ```python
        plot_decision_regions(X_train, y_train.values, clf=model, legend=2)
        plt.xlabel('CGPA')
        plt.ylabel('IQ')
        plt.title('Logistic Regression Decision Boundary')
        plt.show()
        ```

    *   **Save the Trained Model:** The trained model is saved to a pickle file for later use.

        ```python
        pickle.dump(model, open('model.pkl', 'wb'))
        ```

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request with your changes.

## License

This project is licensed under the [MIT License](LICENSE).