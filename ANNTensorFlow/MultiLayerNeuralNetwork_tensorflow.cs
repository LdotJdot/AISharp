using System;
using System.Linq;
using Tensorflow;
using Tensorflow.Keras.Callbacks;
using Tensorflow.Keras.Engine;
using Tensorflow.Keras.Engine.DataAdapters;
using Tensorflow.Keras.Layers;
using Tensorflow.Keras.Metrics;
using Tensorflow.Keras.Optimizers;
using Tensorflow.NumPy;
using static Tensorflow.Binding;
using static Tensorflow.KerasApi;


public class MultiLayerNeuralNetwork_tensorflow
{
  
    private IModel model;
    private readonly int inputSize;
    private readonly int[] hiddenLayers;
    private readonly int outputSize;

    public MultiLayerNeuralNetwork_tensorflow(int inputSize, int[] hiddenLayers, int outputSize)
    {
        this.inputSize = inputSize;
        this.hiddenLayers = hiddenLayers;
        this.outputSize = outputSize;
        BuildModel();
    }

    private void BuildModel()
    {

        // 创建序列模型
        var sequentialModel = keras.Sequential();

        // 添加第一个隐藏层（需要指定输入形状）
        sequentialModel.add(keras.layers.Dense(
            units: hiddenLayers[0],
            input_shape: new Shape(inputSize),
            activation: "relu"
        ));

        // 添加剩余的隐藏层
        for (int i = 1; i < hiddenLayers.Length; i++)
        {
            sequentialModel.add(keras.layers.Dense(
                units: hiddenLayers[i],
                activation: "relu"
            ));

            // 可选：添加Dropout防止过拟合
            if (i < hiddenLayers.Length - 1)
            {
                sequentialModel.add(keras.layers.Dropout(0.2f));
            }
        }

        // 添加输出层
        string outputActivation = "linear" ;
        if (outputSize == 1)
        {
            outputActivation = "linear";
        }
        else if (outputSize == 2)
        {
            outputActivation = "sigmoid";
        }
        else
        {
            outputActivation = "softmax";            
        }

        sequentialModel.add(keras.layers.Dense(
            units: outputSize,
            activation: outputActivation
        ));

        this.model = sequentialModel;

        
        Console.WriteLine("模型结构:");
        model.summary();
    }


    /// <summary>
    /// 训练神经网络模型
    /// </summary>
    /// <param name="xTrain">训练集特征数据，形状为 (样本数, 特征数)</param>
    /// <param name="yTrain">训练集标签数据，形状为 (样本数, 输出维度) 或 (样本数,)</param>
    /// <param name="xTest">验证集特征数据，用于监控训练过程中的模型性能</param>
    /// <param name="yTest">验证集标签数据，用于计算验证损失和准确率</param>
    /// <param name="learningRate">学习速率，控制参数更新的步长大小。默认值 0.001f</param>
    /// <param name="epochs">最大训练轮数，一个epoch表示完整遍历一次训练集。默认值 100</param>
    /// <param name="batchSize">批次大小，每次参数更新使用的样本数量。默认值 32</param>
    /// <param name="targetLoss">目标损失值，当验证损失达到此值时提前停止训练。为 null 时不启用此条件</param>
    /// <param name="targetAccuracy">目标准确率，当验证准确率达到此值时提前停止训练。为 null 时不启用此条件</param>
    /// <param name="verbose">是否显示训练进度。true 显示详细进度，false 不显示。默认值 true</param>
    /// <example>
    /// 使用示例：
    /// <code>
    /// // 基本训练
    /// model.Train(xTrain, yTrain, xTest, yTest);
    /// 
    /// // 自定义参数训练
    /// model.Train(xTrain, yTrain, xTest, yTest, 
    ///     learningRate: 0.01f,
    ///     epochs: 200,
    ///     batchSize: 64,
    ///     targetLoss: 0.01f,
    ///     verbose: true);
    /// </code>
    /// </example>
    public void Train(NDArray xTrain, NDArray yTrain, NDArray xTest, NDArray yTest,
                  float learningRate = 0.001f,
                  int epochs = 100,
                  int batchSize = 32,
                  float? targetLoss = null,
                  float? targetAccuracy = null,
                  bool verbose = true)
    {
        Console.WriteLine($"开始训练神经网络...");
        Console.WriteLine($"训练集: {xTrain.shape[0]} 样本, {xTrain.shape[1]} 特征");
        Console.WriteLine($"验证集: {xTest.shape[0]} 样本");
        Console.WriteLine($"训练配置: 学习速率={learningRate}, 最大轮数={epochs}, 批次大小={batchSize}");

        if (targetLoss.HasValue)
            Console.WriteLine($"停止条件: 目标损失 ≤ {targetLoss.Value}");
        if (targetAccuracy.HasValue)
            Console.WriteLine($"停止条件: 目标准确率 ≥ {targetAccuracy.Value}");

        // 重新编译模型以应用新的学习速率
        CompileModelOptimizer(model, learningRate, outputSize);

        /* ---------- 1. 构造 EarlyStopping 回调 ---------- */
        List<ICallback> cbList = new();

        if (targetLoss.HasValue || targetAccuracy.HasValue)
        {
            var targetCallback = new TargetReachedCallback(
                model,
                targetAccuracy: targetAccuracy,
                targetLoss: targetLoss,
                verbose: verbose
            );
            cbList.Add(targetCallback);
        }

        /* ---------- 2. 开始训练 ---------- */
        model.fit(
            xTrain, yTrain,
            batch_size: batchSize,
            epochs: epochs,
            validation_data: (xTest, yTest),
            verbose:  -1,   // 0=静默，1=进度条，2=每 epoch 一行
            callbacks: cbList
        );
    }

    public void CompileModelOptimizer(IModel model, float learningRate, int outputSize)
    {
        // 在训练前重新编译模型以应用新的学习速率
        var optimizer = keras.optimizers.Adam(learningRate);

        // 编译模型

        if (outputSize == 1)
        {
            // 二分类问题
            model.compile(
                optimizer: optimizer,
                loss: keras.losses.MeanSquaredError(),
                metrics: new[] { "mean_absolute_error" }
            );
        }
        else if (outputSize == 2)
        {
            // 二分类问题
            model.compile(
                optimizer: optimizer,
                loss: keras.losses.BinaryCrossentropy(),
                metrics: new[] { "accuracy" }
            );
        }
        else
        {
            // 多分类问题
            model.compile(
                optimizer: optimizer,
                loss: keras.losses.CategoricalCrossentropy(),
                metrics: new[] { "accuracy" }
            );
        }
    }



    public NDArray Predict(NDArray x)
    {
        var tensorResult = model.predict(x);
        return tensorResult.numpy(); // 将 Tensor 转换为 NDArray
    }

    public Dictionary<string, float> Evaluate(NDArray xTest, NDArray yTest)
    {
        return model.evaluate(xTest, yTest, return_dict: true);
    }

    // 计算准确率的辅助方法
    public float CalculateAccuracy(NDArray xTest, NDArray yTest)
    {
        var predictions = Predict(xTest);
        int correct = 0;
        int total = (int)predictions.shape[0];

        for (int i = 0; i < total; i++)
        {
            if (outputSize == 1)
            {
                // 二分类
                float predictedProb = (float)predictions[i, 0];
                float actual = (float)yTest[i, 0];
                bool predictedClass = predictedProb > 0.5f;
                bool actualClass = actual > 0.5f;

                if (predictedClass == actualClass)
                    correct++;
            }
            else
            {
                // 多分类
                int predictedClass = ArgMax(predictions, i);
                int trueClass = ArgMax(yTest, i);

                if (predictedClass == trueClass)
                    correct++;
            }
        }

        return (float)correct / total;
    }

    private int ArgMax(NDArray array, int row)
    {
        int maxIndex = 0;
        float maxValue = float.MinValue;

        for (int j = 0; j < array.shape[1]; j++)
        {
            float value = (float)array[row, j];
            if (value > maxValue)
            {
                maxValue = value;
                maxIndex = j;
            }
        }

        return maxIndex;
    }

    public void SaveModel(string path)
    {
        model.save(path);
        Console.WriteLine($"模型已保存到: {path}");
    }

    public void LoadModel(string path)
    {
        model = keras.models.load_model(path);
        Console.WriteLine($"模型已从 {path} 加载");
    }
}