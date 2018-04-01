# Synthesizing Text from Lip Movements

_Pragathi Praveena, Yogesh Chockalingam, Sukanya Venkataraman_


Traditionally synthesizing text from lip movements has been done by applying various vision
algorithms, such as feature extraction (from images) and optical flow/movement estimation (for
feature extraction from videos). With the recent advent of neural networks, various deep
learning architectures have been applied to automate the process. We propose a combination
of the two: preprocessing video frames using existing vision pipelines, and training classifiers
on this to recognize words and/or sentences.

Within this context, we also wish to explore the use of traditional vision algorithms in
processing pipeline: Do vision algorithms play any significance? Can we improve the
accuracy/reduce resource consumption (such as time taken to train a model) by using them?
What exactly are the features of an image/video that a neural network learns, and how can we
improve upon these? Or can we use the vision algorithms to make predictions after or in
combination with the outcome of a neural network’s prediction?

## Implementing state-of-art

### Datasets
We acquired the following four datasets for training and testing the implementation. The first three datasets require consent.

[Lip Reading in the Wild](http://www.robots.ox.ac.uk/~vgg/data/lip_reading/)

[Multi-View Lip Reading Sentences](http://www.robots.ox.ac.uk/~vgg/data/lip_reading_sentences/)

[AVICAR12 audiovisual speech in moving cars](http://ifp-08.ifp.uiuc.edu/protected/)

[The GRID audiovisual sentence corpus](http://spandh.dcs.shef.ac.uk/gridcorpus/)

### State-of-art 

[Combining Residual Networks with LSTMs for Lipreading](https://arxiv.org/abs/1703.04105)

Analyzing videos for the purpose of understanding lip movements requires both spatial and temporal understanding of the data. 

### Implementation

Data preparation

In the preprocessing step, we discard the redundant information in the video and focus on the mouth region. 

### Results
### Difficulties
### Change in direction