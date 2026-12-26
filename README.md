# Machine Learning Lab

Lab programs and lecture presentations of the book **Machine Learning** by Dr. Upendra Singh, Department of Information Technology, SGSITS Indore.

There are twelve labs in Python, from the first model to neural networks and an AI agent. Every program comes with its real output.

## What is in this repository

| Item | Description |
|---|---|
| [Machine_Learning_Lab_Programs_Version_2](Machine_Learning_Lab_Programs_Version_2) | Current lab programs. Each `labNN.py` has a `labNN_output.txt` with the output of a real run. |
| [Machine_Learning_Lab_Programs_Version_1.zip](Machine_Learning_Lab_Programs_Version_1.zip) | Earlier version of the same programs, as one zip file. |
| [Lecture Presentations](https://github.com/usingh49/machine-learning-lab/releases/tag/v1.0) | Five view-only slide shows (`.ppsx`), one per topic of the course. They are in the release, because they are too large for the file list. |

Version 2 differs from Version 1 in Lab 4 (the polynomial, Ridge and Lasso models use degree 5 in place of degree 6) and in its README.

## How to start

1. Download this repository (Code, then Download ZIP) and open the folder `Machine_Learning_Lab_Programs_Version_2`.
2. Install the packages. TensorFlow is needed only for Labs 9, 10, 11 and 12b.

```
pip install numpy pandas matplotlib scikit-learn scipy
pip install tensorflow
```

3. Run a program in that folder:

```
python lab01.py
```

Keep `loan_data.py` in the same folder, because Labs 5 and 6 read their data from it. Labs 1, 9 and 12b save their charts as PNG files.

## Lab programs

| Lab | Topic | Program | Result |
|---|---|---|---|
| 1 | ML Setup and Basic Workflow | [lab01.py](Machine_Learning_Lab_Programs_Version_2/lab01.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab01_output.txt) |
| 2 | Numeric Data Preprocessing Pipeline | [lab02.py](Machine_Learning_Lab_Programs_Version_2/lab02.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab02_output.txt) |
| 3 | Model Evaluation and Hyperparameter Tuning | [lab03.py](Machine_Learning_Lab_Programs_Version_2/lab03.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab03_output.txt) |
| 4 | Regression Models | [lab04.py](Machine_Learning_Lab_Programs_Version_2/lab04.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab04_output.txt) |
| 5 | Classification Models | [lab05.py](Machine_Learning_Lab_Programs_Version_2/lab05.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab05_output.txt) |
| 6 | Ensemble Learning | [lab06.py](Machine_Learning_Lab_Programs_Version_2/lab06.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab06_output.txt) |
| 7 | Unsupervised Learning: Clustering | [lab07.py](Machine_Learning_Lab_Programs_Version_2/lab07.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab07_output.txt) |
| 8 | Text Preprocessing and Text Classification | [lab08.py](Machine_Learning_Lab_Programs_Version_2/lab08.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab08_output.txt) |
| 9 | ANN on a Numeric Dataset | [lab09.py](Machine_Learning_Lab_Programs_Version_2/lab09.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab09_output.txt) |
| 10 | CNN for Image Classification | [lab10.py](Machine_Learning_Lab_Programs_Version_2/lab10.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab10_output.txt) |
| 11 | RNN and LSTM for Sequence Data | [lab11.py](Machine_Learning_Lab_Programs_Version_2/lab11.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab11_output.txt) |
| 12 | Track A: Q-learning and SARSA in a grid world | [lab12a.py](Machine_Learning_Lab_Programs_Version_2/lab12a.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab12a_output.txt) |
| 12 | Track B: autoencoder for digits | [lab12b.py](Machine_Learning_Lab_Programs_Version_2/lab12b.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab12b_output.txt) |
| 12 | Track C: chatbot agent with rules and learning | [lab12c.py](Machine_Learning_Lab_Programs_Version_2/lab12c.py) | [output](Machine_Learning_Lab_Programs_Version_2/lab12c_output.txt) |
| extra | Makes the loan data of Labs 5 and 6 | [loan_data.py](Machine_Learning_Lab_Programs_Version_2/loan_data.py) |  |
| extra | Features of a sound and of a small video (NumPy and Matplotlib) | [audio_video.py](Machine_Learning_Lab_Programs_Version_2/audio_video.py) | [output](Machine_Learning_Lab_Programs_Version_2/audio_video_output.txt) |

Every program was run with Python 3.13, NumPy 2.5, Pandas 3.1, Scikit-learn 1.10 and TensorFlow 2.22 (Keras 3.16). With other versions the last digits can be different.

## Presentations

The slide shows are view-only `.ppsx` files in the [Lecture Presentations release](https://github.com/usingh49/machine-learning-lab/releases/tag/v1.0). Download one, open it in PowerPoint and it starts as a slide show.

| Topic | Download | Chapters | Lectures | Labs |
|---|---|---|---|---|
| Fundamentals of Machine Learning and AI | [Fundamentals_of_ML_and_AI.ppsx](https://github.com/usingh49/machine-learning-lab/releases/download/v1.0/Fundamentals_of_ML_and_AI.ppsx) | 1 to 6 | 1 to 6 | 1 |
| Data Preparation and Model Evaluation | [Data_Preparation_and_Model_Evaluation.ppsx](https://github.com/usingh49/machine-learning-lab/releases/download/v1.0/Data_Preparation_and_Model_Evaluation.ppsx) | 7 to 18 | 7 to 12 | 2, 3, 8 |
| Supervised and Unsupervised Learning Algorithms | [Supervised_and_Unsupervised_Learning.ppsx](https://github.com/usingh49/machine-learning-lab/releases/download/v1.0/Supervised_and_Unsupervised_Learning.ppsx) | 19 to 33 | 13 to 18 | 4 to 8 |
| Deep Learning Models and Architectures | [Deep_Learning.ppsx](https://github.com/usingh49/machine-learning-lab/releases/download/v1.0/Deep_Learning.ppsx) | 34 to 52 | 19 to 24 | 9 to 11 |
| Advanced Machine Learning and Emerging AI Paradigms | [Reinforcement_Learning_and_Generative_AI.ppsx](https://github.com/usingh49/machine-learning-lab/releases/download/v1.0/Reinforcement_Learning_and_Generative_AI.ppsx) | 53 to 64 | 25 to 30 | 12 |

## Author

Dr. Upendra Singh, Department of Information Technology, SGSITS Indore.
