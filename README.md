# Implied Volatility Prediction using Backward Propagation Neural Network and Random Forest

> IE517 ML in Finance Lab - TeamProject

## Team Members

- Wuji Mike Chen ([@wjchen3](https://gitlab.engr.illinois.edu/wjchen3))
- Aastha Shah ([@ashah357](https://gitlab.engr.illinois.edu/ashah357))
- Aakash Bansal ([@aakashb4](https://gitlab.engr.illinois.edu/aakashb4))
- Piyush Sen ([@piyush2](https://gitlab.engr.illinois.edu/piyush2))
- Saurabh Jamadagni ([@sdj3](https://gitlab.engr.illinois.edu/sdj3))
- Srikari Rallabandi ([@srikari3](https://gitlab.engr.illinois.edu/srikari3))

## Objective

The primary objective of this research project is to assess whether Back Propagation (BP) neural networks can predict implied volatility (IV) for options more effectively than a traditional regressor like Random Forest (RF). The research paper we referred to, _[Implied Volatility Forecast and Option Trading Strategy](https://www.sciencedirect.com/science/article/abs/pii/S1059056020302513?via%3Dihub)_, examines the IV derived from an improved version of the BP algorithm and compares it to the basic BP neural network and Monte Carlo simulation.

## Data

The data for the project comprises daily traded SPX options data from January 1, 2015, to December 31, 2023. A combined dataframe contained approximately 13 million datapoints. As shown in the research paper, we also performed three layers of filtering to arrive at our final dataset in order to ensure accuracy and efficiency. The filters applied were:

- Non-zero transaction volume
- Price of either call or put option is not lower than $0.05
- At-the-money options with 0.45 < ∆ < 0.55

After applying these filters, we reduced the sample size to approximately 275,000 datapoints, with 33 features.

## Methodology

We approached the data using two models – Random Forest and Back Propagation Neural Network. The feature selection for Call options was similar for both models:

| Features        |
| --------------- |
| Moneyness       |
| STRIKE DISTANCE |
| C_LAST          |
| C_BID           |
| C_ASK           |
| C_MID           |
| C_DELTA         |
| C_VEGA          |
| UNDERLYING_LAST |
| C_RHO           |
| C_SIZE 1        |
| C_SIZE 2        |
| DTE             |
| C_VOLUME        |
| C_GAMMA         |
| C_THETA         |
| STRIKE          |

Random Forest is an ensemble learning method that constructs multiple decision trees during training and outputs the class label (for classification) or mean prediction (for regression) of the individual trees. By aggregating the predictions of many trees, Random Forest reduces the risk of overfitting and improves the model’s generalization ability compared to a single decision tree. In this project, we used Random Forest to model implied volatility with feature importance derived from the model to identify key variables driving volatility predictions. The Random Forest model was trained using scikit-learn and evaluated through metrics such as mean squared error (MSE) and R-squared (R2) to assess predictive accuracy.

## Random Forest and Monte Carlo Simulation

The Random Forest regression model, combined with Monte Carlo simulation, serves as the baseline for predicting the implied volatility (IV) of options. Hyperparameter tuning for the Random Forest model is performed using Grid Search to optimize performance.

The Monte Carlo simulation introduces Gaussian noise with mean (µ= 0) and standard deviation (σ= 0.01) to the test features. This approach generates confidence intervals and evaluates error metrics such as Mean Squared Error (MSE) and Mean Absolute Error (MAE) over a sufficiently large number of iterations. The simulation also tracks the convergence of predictions through cumulative averaging, providing robustness to the baseline predictions.

The BP neural network model performs data preprocessing and feature engineering, such as calculating moneyness and mid prices. The neural network is constructed using PyTorch, consisting of multiple fully connected layers with ReLU activations, and trained to minimize the mean squared error using the Adam optimizer. The model’s performance is evaluated by comparing predicted and actual implied volatility values over time, with results visualized to demonstrate the model’s predictive accuracy. We also compare the training and test mean squared errors (MSE) to report any underfitting or overfitting.

We aim to evaluate each model’s performance in fitting the test data and compare their effectiveness against one another. With a substantial dataset covering an 8-year period, we anticipate that the models will demonstrate robust predictive capabilities. The evaluation will focus on key metrics such as mean squared error and mean absolute error to quantify model accuracy and generalization. Additionally, we expect the models to capture temporal patterns and trends in the data, providing insights into their applicability for long-term financial forecasting.
