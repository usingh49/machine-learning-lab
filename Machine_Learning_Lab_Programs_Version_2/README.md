# Machine Learning Lab

Python programs of the book **Machine Learning** by Dr. Upendra Singh.
There are twelve labs, from the first model to neural networks and an AI agent. Every program comes with its real output.

## How to start

1. Download [Machine_Learning_Lab_Programs.zip](Machine_Learning_Lab_Programs.zip) and unpack it.
2. Install the packages. TensorFlow is needed only for Labs 9, 10, 11 and 12b.

```
pip install numpy pandas matplotlib scikit-learn scipy
pip install tensorflow
```

3. Run a program in this folder:

```
python lab01.py
```

Keep `loan_data.py` in the same folder, because Labs 5 and 6 read their data from it. Labs 1, 9 and 12b save their charts as PNG files.

## Programs

| Lab | Topic | Program | Result |
|---|---|---|---|
| 1 | ML Setup and Basic Workflow | [lab01.py](lab01.py) | [output](lab01_output.txt) |
| 2 | Numeric Data Preprocessing Pipeline | [lab02.py](lab02.py) | [output](lab02_output.txt) |
| 3 | Model Evaluation and Hyperparameter Tuning | [lab03.py](lab03.py) | [output](lab03_output.txt) |
| 4 | Regression Models | [lab04.py](lab04.py) | [output](lab04_output.txt) |
| 5 | Classification Models | [lab05.py](lab05.py) | [output](lab05_output.txt) |
| 6 | Ensemble Learning | [lab06.py](lab06.py) | [output](lab06_output.txt) |
| 7 | Unsupervised Learning: Clustering | [lab07.py](lab07.py) | [output](lab07_output.txt) |
| 8 | Text Preprocessing and Text Classification | [lab08.py](lab08.py) | [output](lab08_output.txt) |
| 9 | ANN on a Numeric Dataset | [lab09.py](lab09.py) | [output](lab09_output.txt) |
| 10 | CNN for Image Classification | [lab10.py](lab10.py) | [output](lab10_output.txt) |
| 11 | RNN and LSTM for Sequence Data | [lab11.py](lab11.py) | [output](lab11_output.txt) |
| 12 | Track A: Q-learning and SARSA in a grid world | [lab12a.py](lab12a.py) | [output](lab12a_output.txt) |
| 12 | Track B: autoencoder for digits | [lab12b.py](lab12b.py) | [output](lab12b_output.txt) |
| 12 | Track C: chatbot agent with rules and learning | [lab12c.py](lab12c.py) | [output](lab12c_output.txt) |
| extra | Makes the loan data of Labs 5 and 6 | [loan_data.py](loan_data.py) |  |
| extra | Features of a sound and of a small video (NumPy and Matplotlib) | [audio_video.py](audio_video.py) | [output](audio_video_output.txt) |

Every program was run with Python 3.13, NumPy 2.5, Pandas 3.1, Scikit-learn 1.10 and TensorFlow 2.22 (Keras 3.16). With other versions the last digits can be different.
