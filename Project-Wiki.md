# Synthesizing Text from Lip Movements

_Pragathi Praveena, Yogesh Chockalingam, Sukanya Venkataraman_

**Analyze merits of traditional computer vision techniques within the deep learning pipeline in the context of synthesizing text from lip movements**

Traditionally synthesizing text from lip movements has been done by applying various vision
algorithms, such as feature extraction (from images) and optical flow/movement estimation (for
feature extraction from videos). With the recent advent of neural networks, various deep
learning architectures have been applied to automate the process. We propose a combination
of the two: preprocessing video frames using existing vision pipelines, and training classifiers
on this to recognize words and/or sentences.

Within this context, we also wish to explore the merits of traditional vision algorithms in
processing pipeline: Do vision algorithms play any significance? Can we improve the
accuracy/reduce resource consumption (such as time taken to train a model) by using them?
What exactly are the features of an image/video that a neural network learns, and how can we
improve upon these? Or can we use the vision algorithms to make predictions after or in
combination with the outcome of a neural network’s prediction?

## Motivation
### Merits of Computer Vision algorithms
Extracting features using traditional computer vision algorithms such as optical flow, give us better understanding and control over model training. We can debug better and perform faster, well informed iterations (as opposed to blind hyper parameter tuning) to produce (hopefully!) better results.  

### Lip reading
Lip reading is not just an extremely interesting technical problem to solve, but also has a ton of applications, such as using it in combination with speech to improve speech to text translations and using it standalone in environments when speech data is noisy (for eg., multiple speakers). Additionally, it is also a perfect application to test our overall goal of merits of computer vision algorithms - features for lip reading are (mostly) limited to lip and jaw movements, thus reducing the amount of feature engineering we might need to do.

## Datasets
We tested the model and our hypothesis on the following datasets:

[AV Letters Database](http://www.ee.surrey.ac.uk/Projects/LILiR/datasets/avletters1/index.html) - 10 speakers, 26 letters (of the English alphabet)

[The GRID audiovisual sentence corpus](http://spandh.dcs.shef.ac.uk/gridcorpus/) - 37 speakers, English sentences (6 words)

## State-of-art
![Model](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/lipnet.PNG)
Depicted above is the architecture of the [state of the art](https://arxiv.org/pdf/1703.04105.pdf) inspired from [LipNet](https://arxiv.org/pdf/1611.01599.pdf). The following are the main components:

**1. Facial landmarks and data augmentation:**

   Used to detect the facial key points and isolate only those points around the lips, jaw and chin. Augmentation  is used to increase the robustness of the network.

**2. Spatio-temporal front-end**

   Since lip reading needs a sequence of frames to analyze and detect the spoken word, we need not only the    spatial components of the image, but also these components across time. These features are extracted using a 3D [convolutional network](https://en.wikipedia.org/wiki/Convolutional_neural_network).

**3. Residual Network**

   This is an off the shelf 34-layer [ResNet](https://arxiv.org/pdf/1512.03385.pdf) used to better extract features from the input frames.

**4. Bidirectional LSTM back-end with Connectionist Temporal Classification (CTC) loss.**

The process of detecting the spoken word over time manifests as a time series problem and hence we use a recurrent neural network as the last layer. We use dual bidirectional LSTM layers and use the CTC loss over the outputs. The main advantage of CTC loss is that we don't have to align the frames and the spoken word in the training data. You can read more about CTC loss [here](https://medium.com/corti-ai/ctc-networks-and-language-models-prefix-beam-search-explained-c11d1ee23306) and [here](https://gab41.lab41.org/speech-recognition-you-down-with-ctc-8d3b558943f0)

## Implementation

### Proposed Architecture
![Model](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/model.png)

The diagram above depicts our modifications atop the original architecture.  

The convolutional neural net served to extract features from the input frames. These contributed to roughly 20M of the 23M parameters in the architecture and adds a lot of complexity. We propose to replace the entire convolutional network by performing optical flow and passing the flow vectors to the recurrent neural network.  

In addition to that, we also replace the LSTM layer with a GRU layer as the number of parameters is lesser for a GRU layer and hence it's less prone to over-fitting.

### Data preparation

In the preprocessing step, we discard the redundant information in the video and focus on the mouth region. For this we use facial landmarks. Facial landmarks is a subset of the shape prediction problem. A shape predictor gets key points of interest along the shape. The first step here is to detect the face. In this application, all we require is a bounding box for the face. The second step is to detect key facial features. We use [dlib's](http://dlib.net/) facial landmark detector. This pre-trained facial landmark detector trained on [iBUG 300-W dataset](https://ibug.doc.ic.ac.uk/resources/facial-point-annotations/) is used to estimate the location of 68 points that map to facial structures on the face. Points 49 to 68 correspond to the mouth region. The extremes of the landmark points are used to generate a bounding box for the mouth regions. There is potential to use the landmarks for the mouth (and jaw) to track movement across frames for alternate algorithms. 

## Experiments

We both our architecture, and the state-of-the-art on the two data sets - AVLetters and GRID, and used the following metrics for comparison -

1. CTC Loss (Validation + Training)- As explained above. Smaller the loss, better the model.
2. Word/Character error rate - The fraction of character/word substitutions, insertions and deletions to the number of characters/words in the sentence. Smaller the error rate, better the model.
3. Bilingual Evaluation Understudy (BLEU) - A modified form of precision that compares the model output with reference output. Read more [here](https://en.wikipedia.org/wiki/BLEU). Larger the metric, better the model.

### AVLETTERS
We extracted dense optical flow vectors between frames, and fed them as features to the RNN.

The evolution of the predicted output for a test letter (ground truth letter M) is:

![Epoch 1](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_ezgif.com-video-to-gif0.gif) ![Epoch 2](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_ezgif.com-video-to-gif1.gif) ![Epoch 3](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_ezgif.com-video-to-gif2.gif) ![Epoch 6](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_ezgif.com-video-to-gif5.gif) ![Epoch 32](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_ezgif.com-video-to-gif31.gif) ![Epoch 171](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_ezgif.com-video-to-gif170.gif) 

Metric/Architecture | Ours | State-of-art
--- | --- | ---
Number of hyper parameters | __20 Million__ | 23 Million
Time per epoch | __~20 s__ | ~40 s

Since we replace the spatio-temporal front end and resnet with optical flow vectors, our architecture has lesser number of hyper parameters to tune, and reduces the training time per epoch by half.

#### CTC loss
![Training Loss](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_tl.png) 

![Validation Loss](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_vl.png)

*loss_of refers to our proposed model*

*loss refers to the state-of-art*

We perform better than the state-of-art in terms of training loss. However, both architectures begin over fitting by the 50th epoch, as can be observed by the increase in validation loss. This is because AVLetters is a small dataset (780 points) and the task itself (learning letters) is simple(r).

#### WER, CER, BLEU
The metrics are calculated on a validation set

![CER](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_cer.png)

![BLEU](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/av_bleu.PNG)

The state-of-art consistently beats our architecture in terms of BLEU and CER. The difference is, however, negligible.
Please note that for this dataset, WER and CER are the same since we have only alphabets to predict.

### GRID
We extracted sparse and dense optical flow vectors between frames, and fed them as features to the RNN. For the sparse optical flow, we used dlib to extract the key points.

The evolution of the predicted output for a test phrase(ground truth 'lay red at r two please') is:
<center>
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif0.gif" width="180" height="144" title="Epoch 1">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif6.gif" width="180" height="144" title="Epoch 7">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif8.gif" width="180" height="144" title="Epoch 9">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif11.gif" width="180" height="144" title="Epoch 12">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif17.gif" width="180" height="144" title="Epoch 18">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif25.gif" width="180" height="144" title="Epoch 26">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif70.gif" width="180" height="144" title="Epoch 71">
<img src="https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_ezgif.com-video-to-gif150.gif" width="180" height="144" title="Epoch 151">
</center>

Metric/Architecture | Ours-Sparse Optical Flow | Ours-Dense Optical Flow | State-of-art
--- | --- | --- | ---
Number of hyper parameters | __1.6 Million__ | 20 Million | 23 Million
Time per epoch | __~20 s__ | ~40 s | ~60 s

Similar to AVLetters, we have lesser number of parameters to train, and our training time per epoch is lesser as well. Sparse optical flow features are particularly optimised for these metrics.

#### CTC Loss
![Training Loss](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_tl.png) 

![Validation Loss](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_vl.png)

*loss_sparse_of refers to sparse optical flow vectors + RNN*
*loss_sparse_of refers to dense optical flow vectors + RNN*
*loss_orig refers to the state-of-art model*

While the state-of-art beats our proposed model (with both sparse and dense optical flow), our model eventually achieves the same training and validation losses. However, considering that learning sentences is a fairly complex task, we don't overfit.

#### WER, CER, BLEU
All 3 metrics are calculated on a validation set

![CER](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_cer.png)

![WER](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_wer.png)

![BLEU](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/grid_bleu.PNG)

The state-of-art consistenly beats our architecture in terms of BLEU, CER and WER. The difference is, again, negligible. It is also interesting to note that dense optical flow vectors do better than sparse optical flow, an indication that we miss out on some features by only taking dlib's key points.

## Conclusions
Using optical flow vectors as features increases the interpret-ability and speed for training, while reducing the number of parameters to train and produces comparable training and validation losses.

However, we do introduce the complexities that come with feature engineering (insufficiency of features, different feature combinations, etc.). We also don't beat the state-of-art when it comes to metrics like WER, CER and BLEU.
  
## Difficulties and Challenges

We had two main challenges: the state-of-art neural network was complex (Time distributed convolutional layers in combination with bidirectional LSTMs), and the size of data was huge (GRID was a 70GB corpus). Thus, we weren't able to successfully train the neural network on the entire data and report the train and test accuracies. Added to this, the loss function used during training, CTC (Connectionist Temporal Classification) doesn't give good results for small amounts of data, or long time sequences (GRID was 75 frames per video).

## Future Work
* Tuning optical flow features using PCA and Eigen space mapping.
* Training on multiple speakers.
* Data augmentation: Incorporating other feature points including the lower jaws and chin.
* Other applications – Action recognition in videos, summarizing videos e.g. generating highlights of matches and lectures.
