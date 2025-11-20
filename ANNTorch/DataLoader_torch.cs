using System.Diagnostics;
using TorchSharp;
using static TorchSharp.torch;

internal static class DataUtil
{
    public static (IEnumerable<(Tensor, Tensor)> trainLoader,
                   IEnumerable<(Tensor, Tensor)> testLoader,
                   int trainSize,
                   int testSize)
        MakeLoaders(Tensor x, Tensor y, double trainRatio = 0.8, int batchSize = 32)
    {
        Debug.Assert(x.shape[0] == y.shape[0], "样本数不一致");
        int total = (int)x.shape[0];
        int trainCnt = (int)(total * trainRatio);
        int testCnt = total - trainCnt;

        var perm = torch.randperm(total);
        var trainIdx = perm[..trainCnt];
        var testIdx = perm[trainCnt..];

        var xTrain = x.index_select(0, trainIdx);
        var yTrain = y.index_select(0, trainIdx);
        var xTest = x.index_select(0, testIdx);
        var yTest = y.index_select(0, testIdx);

        static IEnumerable<(Tensor, Tensor)> Enumerate(Tensor fx, Tensor fy, int bs)
        {
            int n = (int)fx.shape[0];
            for (int i = 0; i < n; i += bs)
            {
                int take = Math.Min(bs, n - i);
                yield return (fx[i..(i + take)], fy[i..(i + take)]);
            }
        }

        return (Enumerate(xTrain, yTrain, batchSize),
                Enumerate(xTest, yTest, batchSize),
                trainCnt,
                testCnt);
    }
}