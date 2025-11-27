using ANNTensorflow.Tests;
using AnnTorch;
using ANNTorch.Models;
using ANNTorch.Tests;
using System;
using System.Linq;
using Tensorflow.NumPy;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

class Program
{
    static void Main()
    {
        try
        {
            Console.WriteLine("torchsharp 神经网络测试");
            TestFourClassClassification_Torch();
            Console.WriteLine("任意键开始下一项");
            Console.ReadLine();



            Test_torch.Case1();
            Console.WriteLine("任意键开始下一项");
            Console.ReadLine();

            Console.WriteLine("TensorFlow 神经网络测试");
            Test_tensorflow.Case1();
            Console.WriteLine("任意键开始下一项");
            Console.ReadLine();

            TestAddNetwork_Torch();

            Console.WriteLine("任意键开始下一项");
            Console.ReadLine();



            Console.WriteLine("TensorFlow.NET 神经网络测试");

            // 设置随机种子
            DataPreprocessor.SetRandomSeed(42);

            // 1. 测试简单分类
            TestSimpleClassification_TensorFlow();
            Console.WriteLine("任意键开始下一项");
            Console.ReadLine();


            // 2. 测试简单分类
            TestSimple3Classification_TensorFlow();
            Console.WriteLine("任意键开始下一项");
            Console.ReadLine();

            // 3. 测试线性—乘法
            TestMultiplicationEstimator_TensorFlow();
            Console.WriteLine("任意键开始下一项");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"错误: {ex.Message}");
            Console.WriteLine($"堆栈: {ex.StackTrace}");
        }

        Console.WriteLine("按任意键退出...");
        Console.ReadKey();
    }


    static void TestFourClassClassification_Torch()
    {
        // 1. 生成圆形边界二分类数据
        int samplesPerClass = 1000;
        float radius = 5.0f; // 圆的半径

        List<Tensor> innerPoints = new List<Tensor>();
        List<Tensor> outerPoints = new List<Tensor>();

        // 生成数据点
        for (int i = 0; i < samplesPerClass * 2; i++)
        {
            // 在 [-10, 10] 范围内随机生成点
            float pt_x = (float)(new Random().NextDouble() * 20 - 10);
            float pt_y = (float)(new Random().NextDouble() * 20 - 10);

            // 计算到原点的距离
            float distance = (float)Math.Sqrt(pt_x * pt_x + pt_y * pt_y);

            if (distance < radius)
            {
                // 圆内点 -> 类别0
                innerPoints.Add(torch.tensor(new float[] { pt_x, pt_y }));
            }
            else
            {
                // 圆外点 -> 类别1
                outerPoints.Add(torch.tensor(new float[] { pt_x, pt_y }));
            }

            // 如果已经收集够样本，就退出
            if (innerPoints.Count >= samplesPerClass && outerPoints.Count >= samplesPerClass)
                break;
        }

        // 合并所有数据
        // 确保两类样本数量平衡（取较小的数量）
        int minCount = Math.Min(innerPoints.Count, outerPoints.Count);
        innerPoints = innerPoints.Take(minCount).ToList();
        outerPoints = outerPoints.Take(minCount).ToList();

        // 合并数据
        Tensor x_inner = torch.stack(innerPoints.ToArray());
        Tensor x_outer = torch.stack(outerPoints.ToArray());
        Tensor x = torch.cat([x_inner, x_outer], 0);

        // 创建标签：圆内=0, 圆外=1
        Tensor y_inner = torch.zeros(minCount, ScalarType.Int64);
        Tensor y_outer = torch.ones(minCount, ScalarType.Int64);
        Tensor y = torch.cat([y_inner, y_outer], 0);

        Console.WriteLine($"数据统计: 圆内点 {minCount} 个, 圆外点 {minCount} 个");

        // 2. 创建2分类模型
        var model = new ClassificationModel_torch(
            "2Classifier",
            inputSize: 2,
            hiddenLayers: [
                (24, Activation.Relu),
            ],
            numClasses: 2,
            outputActivation: Activation.Softmax
        );

        Console.WriteLine("开始训练2分类模型...");

        // 3. 训练模型
        Train_torch.TrainingLoop(
            x, y,
            model,
            lossFunction: LossEnum.CrossEntropy,
            optimizerType: OptimEnum.Adam,
            lr: 2e-3,
            goal: 1e-4,
            epochs: 1500,
            batchSize: 32
        );

        // 4. 测试预测
        Console.WriteLine("\n测试预测:");

        var TestQuadrantPrediction = (ClassificationModel_torch model, float x, float y, string quadrantName) =>
        {
            using Tensor input = torch.tensor(new float[] { x, y }, new long[] { 1, 2 });
            Tensor probabilities = model.PredictProbabilities(input);
            Tensor predictedClass = model.PredictClasses(input);

            var cat = predictedClass.item<long>();
            Console.WriteLine($"预设{quadrantName} ({x}, {y})=> \t预测类别:{(cat==0?"内部":"外部")}, " +
                              $"概率 [{probabilities[0, 0].item<float>():F3}, " +
                              $"{probabilities[0, 1].item<float>():F3}]");
        };

        // 测试四个象限的样本
        TestQuadrantPrediction(model, 1.0f, 3.2f, "内部");   // 类别0
        TestQuadrantPrediction(model, -2.0f, 3.0f, "内部"); // 类别1  
        TestQuadrantPrediction(model, -5.0f, -6.0f, "外部");// 类别2
        TestQuadrantPrediction(model, 7f, -1.0f, "外部"); // 类别3
        TestQuadrantPrediction(model, 0f, 5.0f, "边缘"); // 类别3
        TestQuadrantPrediction(model, 0f, 6f, "外部"); // 类别3
        TestQuadrantPrediction(model, 3.5f, 4.5f, "外部"); // 类别3
    }


    static void TestAddNetwork_Torch()
    {
        Tensor x = torch.randn(2000, 3).multiply(10);
        Tensor y = x.pow(2).sum(1, true);  // 形状 (2000, 1)

        var model = new SimpleFitting_torch("testModel",
            3,
            [
            (24,Activation.Sigmoid),
            (12,Activation.Relu),
            (3,Activation.Relu),
            ],
            1);


        Train_torch.TrainingLoop(x, y,
                                 model,
                                 lossFunction: LossEnum.MSE,
                                 optimizerType: OptimEnum.Adam,
                                 lr: 5e-3,
                                 goal: 1e-5,
                                 epochs: 5000,
                                 batchSize: 2000);
        using Tensor x_new = torch.tensor(new float[] { 3.14f, 2.5f, 5f }, new long[] { 1, 3 });
        var res = model.pred(x_new);
        Console.WriteLine(res.item<float>());
    }
    static void TestSimpleClassification_TensorFlow()
    {
        Console.WriteLine("=== 简单二分类测试 ===");

        // 生成简单的线性可分数据
        int sampleCount = 500;
        var xData = new float[sampleCount, 2];
        var yLabels = new int[sampleCount];
        var random = new Random(42);

        for (int i = 0; i < sampleCount; i++)
        {
            xData[i, 0] = (float)(random.NextDouble() * 10);
            xData[i, 1] = (float)(random.NextDouble() * 10);

            // 简单线性分类：如果 x1 > x2 则为类别1，否则为类别0
            yLabels[i] = xData[i, 0] > xData[i, 1] ? 1 : 0;
        }

        // 准备数据
        var x = DataPreprocessor.ToNDArray(xData);
        var y = DataPreprocessor.ToCategoricalSimple(yLabels, 2);

        // 使用新的信息打印方法
        DataPreprocessor.PrintDataInfo(x, "特征数据 X");
        DataPreprocessor.PrintDataInfo(y, "标签数据 Y");

        // 标准化
        Console.WriteLine("标准化数据...");
        (x, var xMean, var xStd) = DataPreprocessor.Normalize(x);

        // 标准化后再次计算范围
        DataPreprocessor.PrintDataInfo(x, "标准化后的特征数据");

        // 分割数据
        var (xTrain, xTest, yTrain, yTest) = DataPreprocessor.TrainTestSplit(x, y, 0.2, 42);

        Console.WriteLine($"数据分割完成:");
        Console.WriteLine($"  训练集: {xTrain.shape[0]} 样本");
        Console.WriteLine($"  测试集: {xTest.shape[0]} 样本");

        // 创建和训练模型
        Console.WriteLine("创建神经网络模型...");
        var model = new MultiLayerNeuralNetwork_tensorflow(
            inputSize: 2,
            hiddenLayers: new[] { 32, 16 },
            outputSize: 2
        );

        Console.WriteLine("开始训练模型...");
        model.Train(xTrain, yTrain, xTest, yTest, epochs: 10, batchSize: 16,verbose:false);

        // 测试预测
        Console.WriteLine("\n=== 预测测试 ===");
        var testPoints = new float[,] {
        { 8.0f, 2.0f },  // 应该预测为类别1 (8 > 2)
        { 2.0f, 8.0f },  // 应该预测为类别0 (2 < 8)
        { 5.0f, 5.0f }   // 边界情况
    };

        var testInput = DataPreprocessor.ToNDArray(testPoints);
        testInput = (testInput - xMean) / xStd;

        var predictions = model.Predict(testInput);

        for (int i = 0; i < predictions.shape[0]; i++)
        {
            var probClass1 = (float)predictions[i, 1];
            var predictedClass = probClass1 > 0.5f ? 1 : 0;
            Console.WriteLine($"输入({testPoints[i, 0]}, {testPoints[i, 1]}) -> " +
                            $"预测类别: {predictedClass}, 类别1概率: {probClass1:F4}");
        }

        // 评估模型
        Console.WriteLine("\n=== 模型评估 ===");
        var evaluation = model.Evaluate(xTest, yTest);
        float accuracy = model.CalculateAccuracy(xTest, yTest);

        Console.WriteLine("评估结果:");
        foreach (var item in evaluation)
        {
            Console.WriteLine($"  {item.Key}: {item.Value:F4}");
        }
        Console.WriteLine($"自定义准确率计算: {accuracy:F4}");
    }

    static void TestSimple3Classification_TensorFlow()
    {
        Console.WriteLine("=== 简单三分类测试 ===");

        #region 1. 生成 3 簇扇形数据
        int samplesPerClass = 500;
        int sampleCount = samplesPerClass * 3;
        var xData = new float[sampleCount, 2];
        var yLabels = new int[sampleCount];
        var random = new Random(42);

        for (int i = 0; i < sampleCount; i++)
        {
            // 半径 0–10
            double r = random.NextDouble() * 10;
            // 角度 0–360
            double theta = random.NextDouble() * 2 * Math.PI;

            xData[i, 0] = (float)(r * Math.Cos(theta));
            xData[i, 1] = (float)(r * Math.Sin(theta));

            // 根据角度决定类别
            double degree = theta * 180 / Math.PI;
            yLabels[i] = degree < 120 ? 0 : (degree < 240 ? 1 : 2);
        }
        #endregion

        #region 2. 预处理
        var x = DataPreprocessor.ToNDArray(xData);
        var y = DataPreprocessor.ToCategoricalSimple(yLabels, 3); // 3 列 one-hot
        DataPreprocessor.PrintDataInfo(x, "特征数据 X");
        DataPreprocessor.PrintDataInfo(y, "标签数据 Y");

        Console.WriteLine("标准化数据...");
        (x, var xMean, var xStd) = DataPreprocessor.Normalize(x);
        DataPreprocessor.PrintDataInfo(x, "标准化后的特征数据");

        var (xTrain, xTest, yTrain, yTest) = DataPreprocessor.TrainTestSplit(x, y, 0.2, 42);
        Console.WriteLine($"训练集: {xTrain.shape[0]} 样本, 测试集: {xTest.shape[0]} 样本");
        #endregion

        #region 3. 构建 & 训练
        var model = new MultiLayerNeuralNetwork_tensorflow(
            inputSize: 2,
            hiddenLayers: new[] { 32, 16 },
            outputSize: 3 // 三分类
        );

        model.Train(xTrain, yTrain, xTest, yTest, epochs: 30, batchSize: 32);
        #endregion

        #region 4. 预测几个手工点
        Console.WriteLine("\n=== 预测测试 ===");
        var testPoints = new float[,] {
        { 5.0f,  0.0f },   // 0°  → 类别 0
        { -4.0f, 4.0f },   // 135°→ 类别 1
        { 0.0f, -6.0f }    // 270°→ 类别 2
    };
        var testInput = (DataPreprocessor.ToNDArray(testPoints) - xMean) / xStd;
        var probs = model.Predict(testInput); // shape=(3,3)

        for (int i = 0; i < probs.shape[0]; i++)
        {
            int predClass = 0;
            float maxP = 0;
            for (int k = 0; k < 3; k++)
            {
                float p = (float)probs[i, k];
                if (p > maxP) { maxP = p; predClass = k; }
            }
            Console.WriteLine($"输入({testPoints[i, 0]}, {testPoints[i, 1]}) -> " +
                            $"预测类别: {predClass}, 概率分布: [" +
                            $"{probs[i, 0]:F3}, {probs[i, 1]:F3}, {probs[i, 2]:F3}]");
        }
        #endregion

        #region 5. 评估
        Console.WriteLine("\n=== 模型评估 ===");
        var eval = model.Evaluate(xTest, yTest);
        float acc = model.CalculateAccuracy(xTest, yTest);
        foreach (var kv in eval) Console.WriteLine($"  {kv.Key}: {kv.Value:F4}");
        Console.WriteLine($"自定义准确率: {acc:F4}");
        #endregion
    }
    static void TestMultiplicationEstimator_TensorFlow()
    {
        Console.WriteLine("=== 乘法估计器测试 ===");

        // 生成乘法训练数据
        int sampleCount = 2000;
        var xData = new float[sampleCount, 2];  // 输入：两个数字
        var yData = new float[sampleCount, 1];  // 输出：乘积

        var random = new Random(42);

        for (int i = 0; i < sampleCount; i++)
        {
            // 生成0-10之间的随机数
            float a = (float)(random.NextDouble() * 10);
            float b = (float)(random.NextDouble() * 10);
            float product = a * b;

            xData[i, 0] = a;
            xData[i, 1] = b;
            yData[i, 0] = product;
        }

        // 准备数据
        var x = DataPreprocessor.ToNDArray(xData);
        var y = DataPreprocessor.ToNDArray(yData);

        DataPreprocessor.PrintDataInfo(x, "乘法输入数据");
        DataPreprocessor.PrintDataInfo(y, "乘法输出数据");

        // 标准化输入数据（输出数据不标准化，因为我们想要实际的乘积值）
        Console.WriteLine("标准化输入数据...");
        (x, var xMean, var xStd) = DataPreprocessor.Normalize(x);

        // 分割数据
        var (xTrain, xTest, yTrain, yTest) = DataPreprocessor.TrainTestSplit(x, y, 0.2, 42);

        Console.WriteLine($"数据分割完成:");
        Console.WriteLine($"  训练集: {xTrain.shape[0]} 样本");
        Console.WriteLine($"  测试集: {xTest.shape[0]} 样本");

        // 创建和训练模型 - 回归问题，输出层1个神经元，使用线性激活函数
        Console.WriteLine("创建神经网络模型...");
        var model = new MultiLayerNeuralNetwork_tensorflow(
            inputSize: 2,
            hiddenLayers: new[] { 24}, // 更深的网络来学习乘法关系
            outputSize: 1  // 回归问题，输出一个值
        );

        Console.WriteLine("开始训练模型...");
        model.Train(xTrain, yTrain, xTest, yTest,learningRate:0.005f, epochs: 10, batchSize: 5);

        // 测试一些具体的乘法例子
        Console.WriteLine("\n=== 乘法预测测试 ===");

        // 准备测试用例
        var testCases = new (float a, float b, float expected)[]
        {
        (5.0f, 6.0f, 30.0f),
        (2.0f, 3.0f, 6.0f),
        (7.0f, 8.0f, 56.0f),
        (1.5f, 4.0f, 6.0f),
        (0.5f, 10.0f, 5.0f),
        (9.0f, 9.0f, 81.0f)
        };

        foreach (var (a, b, expected) in testCases)
        {
            // 准备输入数据并标准化
            var testInput = DataPreprocessor.ToNDArray(new float[,] { { a, b } });
            testInput = (testInput - xMean) / xStd;

            // 预测
            var prediction = model.Predict(testInput);
            float predictedValue = (float)prediction[0, 0];

            // 计算误差
            float error = Math.Abs(predictedValue - expected);
            float errorPercent = (error / expected) * 100;

            Console.WriteLine($"{a} × {b} = {expected}");
            Console.WriteLine($"  预测: {predictedValue:F4}");
            Console.WriteLine($"  误差: {error:F4} ({errorPercent:F2}%)");
            Console.WriteLine();
        }

        // 评估模型
        Console.WriteLine("=== 模型评估 ===");
        var evaluation = model.Evaluate(xTest, yTest);
        Console.WriteLine("评估结果:");
        foreach (var item in evaluation)
        {
            Console.WriteLine($"  {item.Key}: {item.Value:F4}");
        }
    }
}