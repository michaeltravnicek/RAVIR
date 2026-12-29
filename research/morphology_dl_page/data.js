// Papers, results and thesis ideas shown on the page. Everything here is fixed text written for the page.
const A = 'https://arxiv.org/abs/', D = 'https://doi.org/';
// [who and year, title, link, what it adds]
const PAPERS = {
  layers: [
    ['Davidson & Hummer 1993', 'Morphology neural networks', D + '10.1007/BF01189873', 'one of the early papers that put maximum and minimum neurons into a network.'],
    ['Ritter & Sussner 1996', 'An introduction to morphological neural networks', D + '10.1109/ICPR.1996.547657', 'the classic morphological perceptron.'],
    ['Masci et al. 2012', 'Learning morphological operators with the counter-harmonic mean', A + '1212.2546', 'learns openings, closings and top-hats by gradient descent through a smooth maximum.'],
    ['Franchi et al. 2020', 'Deep morphological networks', D + '10.1016/j.patcog.2020.107246', 'exact dilation and erosion layers trained end to end, mainly for edge detection.'],
    ['Shen et al. 2019', 'Deep morphological neural networks', A + '1909.01532', 'a layer that also chooses between dilation and erosion. Traffic signs: 96.5 % against 90.6 % for a convolutional twin.'],
    ['Nogueira et al. 2019', 'An introduction to deep morphological networks', A + '1906.01751', 'solves artificial shape tasks a CNN fails at (100 % against 58 %), but trains roughly 25 times longer on aerial pictures.'],
    ['Islam et al. 2020', 'Morphological hit-or-miss in deep networks', A + '1912.02259', 'looks for the object and its background at once.'],
    ['Mondal et al. 2019', 'Morphological networks for image de-raining', A + '1901.02411', 'almost the quality of a U-Net with 0.27 % of its weights.'],
  ],
  training: [
    ['Kirszenberg et al. 2021', 'Going beyond p-convolutions (SMorph)', A + '2102.10038', 'smooth dilation and erosion that recover the true shape.'],
    ['Hermary et al. 2022', 'Smooth morphological layers', D + '10.1007/s10851-022-01091-1', 'the longer study of when that works and when it breaks.'],
    ['Blusseau 2024', 'Training morphological networks with gradient descent', A + '2403.12975', 'the theory behind starting values and learning rates.'],
    ['Groenendijk et al. 2023', 'Geometric back-propagation', D + '10.1109/TPAMI.2023.3290615', 'passes the error back through the points where the shape touches the signal.'],
    ['Fotopoulos & Maragos 2025', 'Training deep morphological networks as universal approximators', A + '2505.09710', 'shows that purely morphological networks are not universal, and repairs them with a few linear parts.'],
  ],
  pooling: [
    ['Groenendijk et al. 2022', 'MorphPool', A + '2211.14037', 'pooling and unpooling with learned shapes, tested on three large datasets.'],
    ['Groenendijk et al. 2023', 'HaarNet', A + '2310.07669', 'a large mixed network for colour plus depth. On Cityscapes 0.762 mean IoU against 0.713.'],
    ['Velasco-Forero & Angulo 2022', 'MorphoActivation', A + '2207.06413', 'learns ReLU and pooling together. Up to 3.9 points better on CIFAR-100, but in a network of only two layers.'],
  ],
  skips: [
    ['Masci et al. 2012', 'Counter-harmonic mean', A + '1212.2546', 'early learned top-hats: the output is the difference from the input.'],
    ['Li et al. 2021', 'Morphological operation residual blocks', A + '2103.04026', '3D brain tumours: Dice for the enhancing part rises from 0.631 to 0.673 with a smooth block and a skip.'],
    ['Angulo 2026', 'Lattice theory for deep convolutional learning', A + '2605.24608', 'what ResNet and U-Net skips mean in morphology. Theory only, no experiments.'],
  ],
  recon: [
    ['Velasco-Forero et al. 2022', 'Fixed point layers for geodesic morphological operations', 'https://hal.science/hal-03805667v1', 'reconstruction as a trainable layer, used for measuring objects and for robustness to noise.'],
    ['Morano et al. 2024', 'RRWNet', A + '2402.03166', 'not morphology, but the natural rival: a network that repeatedly refines its own artery and vein map.'],
  ],
  trees: [
    ['Perret & Cousty 2021', 'Component tree loss', A + '2101.08063', 'gradients through a max-tree, for example "keep exactly three peaks". Demonstrated directly on pictures, not yet on a trained network.'],
    ['Gueguen 2021', 'Differentiable Maxtree', 'https://github.com/gueguenster/maxtree/blob/master/publication/README.md', 'a PyTorch layer with a learned filter on tree attributes.'],
    ['Chierchia & Perret 2019', 'Ultrametric fitting by gradient descent', A + '1905.10566', 'learns a whole hierarchy of merging regions.'],
    ['Gu et al. 2024', 'Dual structure-aware image filterings (DSAIF)', A + '2312.07264', 'max-tree and min-tree filtered copies for semi-supervised training.'],
    ['Hu et al. 2019', 'Topology-preserving segmentation', A + '1906.05404', 'a close relative: penalises a wrong number of pieces and holes.'],
  ],
  pde: [
    ['Smets et al. 2021', 'Equivariant deep learning via morphological and linear PDEs', 'https://rduits.win.tue.nl/SSVM2021.pdf', 'the short version. Start here.'],
    ['Smets et al. 2020', 'PDE-based group equivariant CNNs', A + '2001.09046', 'the full theory and the DRIVE experiment.'],
    ['Bellaard et al. 2022', 'Analysis of (sub-)Riemannian PDE-G-CNNs', A + '2210.00935', 'more exact kernels, tested on heart-vessel angiograms and on completing lines.'],
  ],
  watershed: [
    ['Bai & Urtasun 2017', 'Deep watershed transform', A + '1611.08303', 'the network predicts an energy landscape. More than doubled the best published Cityscapes result of its time.'],
    ['Wolf et al. 2017', 'Learned watershed', A + '1704.02249', 'the flooding order itself is a trained network.'],
    ['Lux & Matula 2020', 'Marker-controlled watershed and deep learning', A + '2004.01607', 'from Masaryk University in Brno. Top results on three Cell Tracking Challenge datasets.'],
  ],
  losses: [
    ['Shit et al. 2021', 'clDice', A + '2003.07311', 'the soft skeleton loss. Roads, neurons, retinal and brain vessels.'],
    ['Kirchhoff et al. 2024', 'Skeleton recall loss', A + '2404.03010', 'cheaper, several classes, tested on five datasets on top of nnU-Net.'],
    ['Karimi & Salcudean 2019', 'Reducing the Hausdorff distance', A + '1904.10030', 'three losses, one of them built on erosion.'],
    ['Bokhovkin & Burnaev 2019', 'Boundary loss for remote sensing', A + '1905.07852', 'gets a soft outline from the mask with max-pooling.'],
  ],
  around: [
    ['Gu et al. 2024', 'DSAIF', A + '2312.07264', 'tree-filtered copies of training pictures.'],
    ['Isensee et al. 2018', 'nnU-Net', A + '1809.10486', 'keeps only the largest component when cross-validation says it helps.'],
    ['Heil & Breznik 2023', 'Augmentation for handwritten stenography', A + '2303.02761', 'erosion and dilation made recognition worse.'],
    ['Bouwmans et al. 2026', 'Infrared small target detection, a survey', A + '2610.18276', 'the long history of top-hats for tiny bright targets.'],
  ],
  modern: [
    ['Hu et al. 2021', 'Morphological networks by architecture search', A + '2106.07714', 'dilation, erosion and gradient offered to an automatic search.'],
    ['Cheng & Hsu 2025', 'ChangeDINO', A + '2511.16322', 'a learned morphological head cleans the output of a DINOv3-based model.'],
    ['Lei et al. 2023', 'Hippo-Net', A + '2306.08723', 'learned dilation and erosion inside a vision transformer for the hippocampus.'],
    ['Ahmad et al. 2024', 'MorpMamba', A + '2408.01372', 'morphological tokens for Mamba on hyperspectral pictures.'],
    ['Hu et al. 2026', 'MorphOPC', A + '2605.12528', 'chip-mask design, where the edges really do grow and shrink.'],
    ['Roy et al. 2021', 'Morphological CNNs for hyperspectral pictures', 'https://ieeexplore.ieee.org/document/9451651/', 'dilation and erosion blocks for land-cover classes.'],
  ],
  theory: [
    ['Zhang et al. 2019', 'Max-plus operators for filter selection and pruning', A + '1903.08072', 'a max-plus layer picks one useful filter per class. A 192-neuron layer shrinks to 10 with the same accuracy.'],
    ['Fotopoulos et al. 2024', 'TropNNC', A + '2409.03945', 'compresses ordinary ReLU networks by tropical geometry, without any training data.'],
    ['Fotopoulos et al. 2025', 'Sparse hybrid linear-morphological networks', A + '2504.09289', 'sparse max-plus layers in place of activations make the rest easier to prune.'],
    ['Mondal et al. 2019', 'How far can we go with morphological neurons?', A + '1901.00109', 'what combinations of dilation and erosion neurons can represent.'],
    ['Aouad & Talbot 2024', 'Exact binarized morphological networks', A + '2401.03830', 'when a network can be turned into pure binary morphology without loss.'],
    ['Marcondes & Barrera 2023', 'Discrete morphological neural networks', A + '2309.00588', 'learning operators on binary pictures by search instead of gradients.'],
    ['Angulo 2021', 'Some open questions on morphology in the deep learning era', A + '2105.01339', 'a personal roadmap with many unsolved problems.'],
  ],
};
// [idea, link, task, before → after, mark (1 repeated, 2 smaller, 3 one study), caution]
const RESULTS = [
  ['clDice loss', A + '2003.07311', 'Vessels, DRIVE, U-Net', 'clDice 75.7 → 76.9<br>Dice 74.3 → 75.2', 1, 'Holds on four datasets. A later paper with the much stronger nnU-Net saw a smaller effect: Dice 80.9 → 81.1, errors in the number of pieces 57 → 45.'],
  ['Skeleton recall loss', A + '2404.03010', 'Jaw nerve canal, ToothFairy', 'Dice 71.8 → 74.4', 1, 'Five datasets. On DRIVE Dice barely moves (80.9 → 81.0) but errors in the number of pieces fall from 57 to 39.'],
  ['Erosion-based Hausdorff loss', A + '1904.10030', 'Liver and pancreas CT', 'worst distance<br>46.8 → 31.6 mm<br>32.1 → 27.1 mm', 1, 'Four datasets. Dice did not change significantly. A version with distance maps was better still, at about twice the training time in 3D.'],
  ['Tree-filtered training copies (DSAIF)', A + '2312.07264', 'Heart atrium and pancreas, 10 % labelled', 'Dice 86.8 → 90.2<br>Dice 75.0 → 80.9', 1, 'Three datasets, two base methods, three runs each. The gain is for training with few labels.'],
  ['PDE-G-CNN', A + '2001.09046', 'Vessels, DRIVE', 'Dice 0.819 → 0.822<br>129,432 → 3,678 weights', 2, 'Compared only with small networks. It also ran slower than a plain CNN of the same depth.'],
  ['MorphPool', A + '2211.14037', 'Rooms from depth, 2D-3D-S', 'mean IoU 0.413 → 0.428<br>25.1 → 12.6 M extra weights', 2, 'Also better on two further depth datasets. A tie on colour pictures.'],
  ['HaarNet', A + '2310.07669', 'Streets, Cityscapes; rooms, NYUv2', 'mean IoU 0.713 → 0.762<br>mean IoU 0.504 → 0.507', 2, 'Needs 13.1 instead of 21.8 M extra weights. With ordinary ImageNet starting weights a normal ResNet was better.'],
  ['De-raining network', A + '1901.02411', 'Artificial rain', 'PSNR 29.1 → 28.0<br>6.1 M → 16,780 weights', 2, 'Slightly worse, not better. The point is the size.'],
  ['Residual morphological network', A + '1909.01532', 'Traffic signs, GTSRB', 'accuracy 90.6 → 96.5 %', 2, 'Against a twin with the same structure. A stronger CNN reached 97.9 % with 2.6 times as many weights.'],
  ['Morphological residual block', A + '2103.04026', 'Brain tumour, BraTS', 'Dice, enhancing part<br>0.631 → 0.673', 3, 'The table has no equally large extra convolutional block, so part of the gain may come from size alone.'],
  ['MorphoActivation', A + '2207.06413', 'CIFAR-100', 'accuracy 47.6 → 51.4 %', 3, 'A two-layer network, three runs. On Fashion-MNIST there was no gain.'],
  ['Deep watershed transform', A + '1611.08303', 'Cityscapes, separate objects', 'AP 8.9 → 19.4 %', 3, 'Against the best earlier method in 2017, not a with-and-without test. Long since surpassed.'],
  ['Learned watershed', A + '1704.02249', 'Neurons, CREMI', 'error 0.085 → 0.082', 3, 'A small step over a good classical watershed on the same input.'],
  ['Morphology in architecture search', A + '2106.07714', 'Edges, BSD500; Cityscapes', 'edge score 0.812 → 0.814<br>mean IoU 77.0 → 77.2 %', 3, 'Very small. Dilation alone lowered the edge score to 0.809.'],
  ['Morphological head (ChangeDINO)', A + '2511.16322', 'Changed buildings', 'IoU 85.65 → 85.72<br>IoU 72.54 → 73.46', 3, 'Two datasets. On the first, LEVIR-CD, the difference is only 0.07.'],
  ['MorpMamba', A + '2408.01372', 'Land cover, Salinas', 'accuracy 95.2 → 98.5 %', 3, 'Five scenes. Training and test pixels come from the same picture, which usually flatters results. On LongKou, spatial morphology alone was slightly worse.'],
  ['MorphOPC', A + '2605.12528', 'Chip masks, ICCAD 2013', 'error 47,304 → 42,377', 3, 'The paper removes its morphological modules for the comparison; I did not check whether the size stayed equal.'],
  ['DeepMorphNet', A + '1906.01751', 'Aerial pictures, UC Merced', 'accuracy 75.2 → 76.7 %', 3, 'Within the spread between runs (about 2.3 points), and training took twice as long as its convolutional twin.'],
];
const ABLATION = [
  ['ChangeDINO, SYSU-CD', '72.54', '73.46', 'IoU'], ['ChangeDINO, LEVIR-CD', '85.65', '85.72', 'IoU'],
  ['Search, edges, gradient', '0.812', '0.814', 'edge score'], ['Search, edges, dilation', '0.812', '0.809', 'edge score'], ['Search, Cityscapes', '76.97', '77.23', 'mean IoU'],
  ['MorpMamba, Salinas', '95.20', '98.52', 'accuracy'], ['MorpMamba, LongKou', '99.51', '99.70', 'accuracy'], ['MorphOPC, ICCAD', '47,304', '42,377', 'error'],
];
const READING = [
  ['Soille: Morphological Image Analysis', D + '10.1007/978-3-662-05088-0', 'The textbook. You need erosion to top-hat, reconstruction and watershed. Look the rest up later.'],
  ['Romero-Garcia et al. 2026: Morphological neural networks, a review', D + '10.1007/s10851-026-01349-y', 'The current map of the field in one paper. Read it once quickly and come back to it. A companion review covers <a href="' + D + '10.1007/s10851-026-01348-z">learned image operators</a>.'],
  ['Masci et al. 2012', A + '1212.2546', 'Short and concrete. The whole idea of a learned structuring element, including top-hats.'],
  ['Kirszenberg et al. 2021', A + '2102.10038', 'The smooth maximum done properly. Good first paper to reproduce yourself.'],
  ['Blusseau 2024', A + '2403.12975', 'Why training stalls. Read it before building anything deeper than two layers.'],
  ['Shit et al. 2021: clDice, then Kirchhoff et al. 2024', A + '2003.07311', 'The most useful results in practice, and an example of how a good idea gets a careful second test (<a href="' + A + '2404.03010">skeleton recall</a>).'],
  ['Smets et al. 2021: PDE networks, short version', 'https://rduits.win.tue.nl/SSVM2021.pdf', 'Hard mathematics, but the pictures and the vessel experiment are clear.'],
  ['Perret & Cousty 2021', A + '2101.08063', 'How a gradient gets through a tree. Try it next to the Higra documentation.'],
  ['Fotopoulos & Maragos 2025', A + '2505.09710', 'What purely morphological networks cannot do, and why mixing helps.'],
  ['Angulo 2021: open questions', A + '2105.01339', 'Read it last, with a thesis topic in mind.'],
];
const IDEAS = [
  ['Trainable tree filters for thin structures', 'Put a max-tree inside a segmentation network and learn which objects to keep from several attributes: height, area, length, elongation.', 'The pieces exist (Gueguen, Perret & Cousty, Higra), but I found no careful test against an equally large convolution on real data.', 'Start by filtering the output map of a finished vessel network with three learned attributes. Stop if it does not beat the best fixed area filter.'],
  ['A fair test of when morphology helps', 'The same tasks, the same number of weights, a separately tuned learning rate, and several amounts of data and noise.', 'Many papers miss the equally large rival. Our small tests suggest a simple rule: little data and long reach favour morphology.', 'Take three published blocks and three datasets. The result is useful even if the answer is "rarely".'],
  ['One class per vessel branch', 'Use reconstruction or a tree so that a network decides artery or vein for a whole branch, not pixel by pixel.', 'Spreading helped on artificial vessels with little data. On real pictures it failed because the network made too few mistakes on pictures it had trained on.', 'Train the spreading layer on predictions for pictures the network has not seen, and compare with RRWNet.'],
  ['A skeleton loss for crossing classes', 'clDice and skeleton recall treat each class alone. At a crossing, an artery and a vein share pixels and one skeleton gets cut.', 'The loss family is the best-tested part of the field, so a small, well-measured improvement is realistic.', 'Give crossings their own weight in skeleton recall and measure switched segments, not only Dice.'],
  ['PDE networks with a pretrained partner', 'A few thousand weights are enough on DRIVE. Can such a network correct a large pretrained one instead of replacing it?', 'High risk: demanding mathematics and custom code. High reward if it works with a handful of pictures.', 'First reproduce the DRIVE result, then feed it the large network\'s output.'],
  ['A morphological block before a pretrained network', 'Learned top-hats at full resolution, added through a skip that starts at zero, so small objects survive the first shrinking of the picture.', 'Cheap to try and easy to look inside. ChangeDINO did something similar at the other end of the network. We are testing this now; no result yet.', 'It must beat both no block and an equally large convolutional block in every run.'],
];
