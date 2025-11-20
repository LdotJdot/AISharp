//using System;
//using Tensorflow;
//using Tensorflow.Keras;
//using Tensorflow.Keras.Layers;
//using static Tensorflow.KerasApi;

//public class ConvNet : MultiLayerNeuralNetwork
//{
//    private readonly int[] convFilters;
//    private readonly int[] convKernels;
//    private readonly int[] poolSizes;
//    private readonly float dropoutRate;
//    private readonly Shape inputShape;

//    public ConvNet(Shape inputShape,
//                   int[] convFilters,
//                   int[] convKernels,
//                   int[] poolSizes,
//                   int[] hiddenDense,
//                   int outputSize,
//                   float dropoutRate = 0.25f)
//        : base(0, hiddenDense, outputSize)   // 用 0 占位，避免父类 BuildModel 跑错分支
//    {
//        this.inputShape = inputShape;
//        this.convFilters = convFilters;
//        this.convKernels = convKernels;
//        this.poolSizes = poolSizes;
//        this.dropoutRate = dropoutRate;

//        BuildConvModel();   // 覆盖父类 model
//    }

//    private void BuildConvModel()
//    {
//        var model = keras.Sequential();

//        /* ---------- 卷积段 ---------- */
//        // 第 1 层
//        model.add(keras.layers.Conv2D(
//            convFilters[0],
//            (convKernels[0], convKernels[0]),
//            padding: "same",
//            activation: keras.activations.Relu,   // 只能用实例
//            inputShape: inputShape));

//        model.add(keras.layers.MaxPooling2D((poolSizes[0], poolSizes[0])));

//        // 后续卷积
//        for (int i = 1; i < convFilters.Length; i++)
//        {
//            model.add(keras.layers.Conv2D(
//                convFilters[i],
//                (convKernels[i], convKernels[i]),
//                padding: "same",
//                activation: keras.activations.Relu));   // 实例

//            model.add(keras.layers.MaxPooling2D((poolSizes[i], poolSizes[i])));
//        }

//        /* ---------- 全连接段 ---------- */
//        model.add(new Flatten());
//        model.add(new Dropout(dropoutRate));

//        // Dense 层可以用字符串，保持你原来风格
//        foreach (var u in hiddenLayers)
//            model.add(new Dense(u, activation: "relu"));

//        /* ---------- 输出层 ---------- */
//        string act = outputSize == 1 ? "linear"
//                   : outputSize == 2 ? "sigmoid"
//                   : "softmax";
//        model.add(new Dense(outputSize, activation: act));

//        this.model = model;
//        model.summary();
//    }
//}