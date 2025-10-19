# Movie Recommendation System

## Overview

This repository contains multiple Jupyter notebooks implementing various approaches to a movie recommendation system using the MovieLens dataset. The project leverages collaborative filtering techniques to predict user ratings and provide personalized movie recommendations, with different strategies for training, validation, and optimization.

## Dataset

- **Source**: MovieLens dataset (movies.csv and ratings.csv).
- **Description**: 
  - `movies.csv`: Contains 9,742 rows with `movieId`, `title`, and `genres`.
  - `ratings.csv`: Contains 100,836 rows with `userId`, `movieId`, `rating`, and `timestamp`.
- **Purpose**: Used to build and evaluate recommendation models based on user-movie interactions.

## Features

- **Multiple Approaches**:
  - **Train-Validation-Test Split**: Trains and evaluates a model with a fixed split, providing top-N recommendations and metrics like MAE.
  - **Matrix Factorization**: Explores collaborative filtering using matrix factorization techniques.
  - **K-Fold Cross-Validation**: Implements k-fold validation for robust model assessment and top-N recommendations.
  - **Auto Hyperparameter Tuning**: Initiates a framework for automated hyperparameter optimization (in progress).

## Requirements

- Python 3.x
- Libraries:
  ```
  numpy
  pandas
  tensorflow
  ```
- Optional: GPU support with CUDA and cuDNN for faster training.

## Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/JedAbidi/movie-recommendation-system.git
   cd movie-recommendation-system
   ```

2. **Set Up Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Download Dataset**:
   - Obtain `movies.csv` and `ratings.csv` from the [MovieLens dataset](https://grouplens.org/datasets/movielens/).
   - Place them in the project directory.

## Usage

1. **Run the Notebooks**:
   ```bash
   jupyter notebook with_train_cv_test_split.ipynb
   jupyter notebook CollaborativeFiltering_MatrixFactorization.ipynb
   jupyter notebook with_kfolds.ipynb
   jupyter notebook with_auto_hyperparameter_tuning.ipynb
   ```

2. **Key Steps**:
   - **with_train_cv_test_split.ipynb**: Loads data, trains a model, predicts ratings, and evaluates with test MAE (~0.70).
   - **CollaborativeFiltering_MatrixFactorization.ipynb**: Loads and inspects dataset dimensions for matrix factorization setup.
   - **with_kfolds.ipynb**: Uses k-fold validation to train and recommend movies for a user.
   - **with_auto_hyperparameter_tuning.ipynb**: Begins setup for hyperparameter tuning (further development needed).

3. **Outputs**:
   - Top-10 movie recommendations for a user (e.g., user 10).
   - Evaluation metrics like Test Loss and MAE where applicable.

## Project Structure

```
movie-recommendation-system/
├── movies.csv             # Movie metadata
├── ratings.csv            # User ratings
├── with_train_cv_test_split.ipynb  # Train-test split approach
├── CollaborativeFiltering_MatrixFactorization.ipynb  # Matrix factorization
├── with_kfolds.ipynb      # K-fold cross-validation
├── with_auto_hyperparameter_tuning.ipynb  # Hyperparameter tuning
├── requirements.txt       # Dependencies
├── README.md              # This file
```

## Results

- **Train-Test Split**: Achieved a Test MAE of ~0.70, with recommendations like "Denise Calls Up (1995)".
- **K-Fold**: Provided stable recommendations, e.g., "Lamerica (1994)" for user 10.
- **Matrix Factorization**: Initial setup confirms dataset integrity (9,742 movies, 100,836 ratings).
- **Hyperparameter Tuning**: Framework initiated, awaiting full implementation.

## Future Improvements

- Complete the hyperparameter tuning notebook with tools like Optuna or Ray Tune.
- Enhance matrix factorization with additional regularization or hybrid methods.
- Expand k-fold analysis with more folds or stratified sampling.
- Add visualization of recommendation performance (e.g., RMSE trends).

## Acknowledgments

- [MovieLens](https://grouplens.org/datasets/movielens/) for the dataset.
- [TensorFlow](https://www.tensorflow.org) for the deep learning framework.
- The open-source community for supporting libraries.
