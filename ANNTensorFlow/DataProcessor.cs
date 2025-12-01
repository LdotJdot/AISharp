using System;
using System.Collections.Generic;
using System.Linq;
using Tensorflow;
using Tensorflow.NumPy;

public static class DataPreprocessor
{
    private static Random _random = new Random();

    // 将数据转换为NDArray
    public static NDArray ToNDArray(float[,] data)
    {
        return np.array(data);
    }

    public static NDArray ToNDArray(float[] data)
    {
        return np.array(data);
    }

    // 数据标准化
    public static (NDArray, float, float) Normalize(NDArray data)
    {
        var mean = (float)np.mean(data);

        // 手动计算标准差
        var squaredDiff = np.square(data - mean);
        var variance = (float)np.mean(squaredDiff);
        var std = (float)Math.Sqrt(variance);

        return ((data - mean) / std, mean, std);
    }

    // 创建分类标签（one-hot编码）
    public static NDArray ToCategoricalSimple(int[] labels, int numClasses = -1)
    {
        if (numClasses == -1)
            numClasses = labels.Max() + 1;

        // 先创建全零数组，然后设置对应的位置为1
        var result = np.zeros(new Shape(labels.Length, numClasses), dtype: TF_DataType.TF_FLOAT);

        for (int i = 0; i < labels.Length; i++)
        {
            // 使用切片设置值
            result[i, labels[i]] = 1.0f;
        }

        return result;
    }

    // 手动计算最小值和最大值
    public static (float min, float max) GetMinMaxManual(NDArray data)
    {
        if (data.ndim == 0)
        {
            var value = (float)data;
            return (value, value);
        }

        float min = float.MaxValue;
        float max = float.MinValue;

        // 遍历所有元素计算最小最大值
        if (data.shape.Length == 1)
        {
            // 一维数组
            for (int i = 0; i < data.shape[0]; i++)
            {
                var value = (float)data[i];
                if (value < min) min = value;
                if (value > max) max = value;
            }
        }
        else if (data.shape.Length == 2)
        {
            // 二维数组
            for (int i = 0; i < data.shape[0]; i++)
            {
                for (int j = 0; j < data.shape[1]; j++)
                {
                    var value = (float)data[i, j];
                    if (value < min) min = value;
                    if (value > max) max = value;
                }
            }
        }
        else
        {
            // 对于更高维度的数组，使用ToArray方法
            var flatArray = data.ToArray<float>();
            foreach (var value in flatArray)
            {
                if (value < min) min = value;
                if (value > max) max = value;
            }
        }

        return (min, max);
    }

    public static void SetRandomSeed(int seed)
    {
        _random = new Random(seed);
    }

    // 分割训练集和测试集 - 完全手动实现
    public static (NDArray, NDArray, NDArray, NDArray) TrainTestSplit(
        NDArray x, NDArray y, double testSize = 0.2, int? randomState = null)
    {
        if (randomState.HasValue)
            _random = new Random(randomState.Value);

        int sampleCount = (int)x.shape[0];
        int xFeatures = (int)x.shape[1];
        int yFeatures = (int)y.shape[1];

        Console.WriteLine($"数据分割: 样本数={sampleCount}, X特征数={xFeatures}, Y特征数={yFeatures}");

        // 创建索引并打乱
        var indices = Enumerable.Range(0, sampleCount).ToArray();
        Shuffle(indices);

        int testCount = (int)(sampleCount * testSize);
        int trainCount = sampleCount - testCount;

        Console.WriteLine($"分割: 训练集={trainCount}, 测试集={testCount}");

        // 手动创建训练集和测试集
        var xTrainData = new float[trainCount, xFeatures];
        var xTestData = new float[testCount, xFeatures];
        var yTrainData = new float[trainCount, yFeatures];
        var yTestData = new float[testCount, yFeatures];

        // 填充训练集
        for (int i = 0; i < trainCount; i++)
        {
            int sourceIndex = indices[i];

            // 复制 x 数据
            for (int j = 0; j < xFeatures; j++)
            {
                xTrainData[i, j] = (float)x[sourceIndex, j];
            }

            // 复制 y 数据
            for (int j = 0; j < yFeatures; j++)
            {
                yTrainData[i, j] = (float)y[sourceIndex, j];
            }
        }

        // 填充测试集
        for (int i = 0; i < testCount; i++)
        {
            int sourceIndex = indices[trainCount + i];

            // 复制 x 数据
            for (int j = 0; j < xFeatures; j++)
            {
                xTestData[i, j] = (float)x[sourceIndex, j];
            }

            // 复制 y 数据
            for (int j = 0; j < yFeatures; j++)
            {
                yTestData[i, j] = (float)y[sourceIndex, j];
            }
        }

        // 转换为 NDArray
        var xTrain = np.array(xTrainData);
        var xTest = np.array(xTestData);
        var yTrain = np.array(yTrainData);
        var yTest = np.array(yTestData);

        Console.WriteLine($"分割完成: X训练集形状={xTrain.shape}, Y训练集形状={yTrain.shape}");

        return (xTrain, xTest, yTrain, yTest);
    }

    // 洗牌算法
    private static void Shuffle(int[] array)
    {
        int n = array.Length;
        for (int i = 0; i < n; i++)
        {
            int r = i + _random.Next(n - i);
            int temp = array[r];
            array[r] = array[i];
            array[i] = temp;
        }
    }

    // 简单的数据统计信息
    public static void PrintDataInfo(NDArray data, string name = "数据")
    {
        var (min, max) = GetMinMaxManual(data);
        var mean = (float)np.mean(data);

        Console.WriteLine($"{name}信息:");
        Console.WriteLine($"  形状: {data.shape}");
        Console.WriteLine($"  范围: [{min:F2}, {max:F2}]");
        Console.WriteLine($"  均值: {mean:F2}");
        Console.WriteLine($"  数据类型: {data.dtype}");
    }
}