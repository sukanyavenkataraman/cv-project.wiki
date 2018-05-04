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

## Motivation
* **Interpretability**
1. Better understanding and control over what features should be used for learning
2. Easier to debug

* **Lip reading** 
1. In combination with speech – Better interpretation by augmenting video and audio streams.
2. Independently – Useful in cases when sounds are difficult to decode (noisy environment, multiple speakers)


## Implementing state-of-art

[Combining Residual Networks with LSTMs for Lipreading](https://arxiv.org/abs/1703.04105)

Analyzing videos for the purpose of understanding lip movements requires both spatial and temporal understanding of the data. 

## Datasets
We acquired the following four datasets for training and testing the implementation. The first three datasets required consent.

[Lip Reading in the Wild](http://www.robots.ox.ac.uk/~vgg/data/lip_reading/)

[Multi-View Lip Reading Sentences](http://www.robots.ox.ac.uk/~vgg/data/lip_reading_sentences/)

[AVICAR12 audiovisual speech in moving cars](http://ifp-08.ifp.uiuc.edu/protected/)

[The GRID audiovisual sentence corpus](http://spandh.dcs.shef.ac.uk/gridcorpus/)

## Implementation

### Data preparation

In the preprocessing step, we discard the redundant information in the video and focus on the mouth region. For this we use facial landmarks. Facial landmarks is a subset of the shape prediction problem. A shape predictor gets key points of interest along the shape. The first step here is to detect the face. In this application, all we require is a bounding box for the face. The second step is to detect key facial features. We use dlib's facial landmark detector. This pre-trained facial landmark detector trained on [iBUG 300-W dataset](https://ibug.doc.ic.ac.uk/resources/facial-point-annotations/) is used to estimate the location of 68 points that map to facial structures on the face. Points 49 to 68 correspond to the mouth region. The extremes of the landmark points are used to generate a bounding box for the mouth regions. There is potential to use the landmarks for the mouth (and jaw) to track movement across frames for alternate algorithms. 

### State-of-art

We implemented two state-of-art networks for Lipreading - https://arxiv.org/pdf/1703.04105.pdf and https://arxiv.org/abs/1611.01599. We also implemented a combination of the two networks: we took the spatial feature learning from the first paper, and combined it with the temporal feature learning from the second paper.

Our code can be found on - https://github.com/sukanyavenkataraman/cv-project

## Results

1. Successfully built a data pipeline that takes videos, crops the mouth and feeds that into the machine learning pipeline
2. Implemented the state-of-art as well as variations of it

## Difficulties

We had two main challenges: the state-of-art neural network was complex (Time distributed convolutional layers in combination with bidirectional LSTMs), and the size of data was huge (GRID was a 70GB corpus). Thus, we weren't able to successfully train the neural network on the entire data and report the train and test accuracies. Added to this, the loss function used during training, CTC (Connectionist Temporal Classification) doesn't give good results for small amounts of data, or long time sequences (GRID was 75 frames per video). 

## Change in direction

Given the complexity of state-of-art neural network, and the size of data, we have decided to go from implementing a simple machine learning models on smaller data sets, to then training the more complex state-of-art. The simpler models also give us more scope for augmenting data using computer vision techniques. The following is our proposal -

Of all the datasets we came across in LipReading literature, we have picked out the following 4 -

1. AVLetter (http://www.ee.surrey.ac.uk/Projects/LILiR/datasets/avletters1/index.html) - For alphabets
2. AVICAR - For digits
3. BBC TV (Lip reading in the Wild)- For words
4. GRID - For sentences

We then plan to test the above 4 with the following machine learning models -
1. Linear regression, SVM
2. http://ieeexplore.ieee.org/document/982900/ - Hidden markov models (CTC is essentially an advanced version of this)
3. Neural networks (already implemented)

To augment/extract features from data, we plan to determine the optical flow across frames in a video.

Another feature we wish to learn is start and end of words in a video, which believe will be useful when progressing from learning words to learning sentences.

