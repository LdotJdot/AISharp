using System;
using System.Drawing;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.utils;

namespace AnnTorch
{
    public class Train_torch
    {
        private readonly static int _logInterval = 100;


        /// <summary>
        /// 只需：输入tensor，输出tensor，选个loss，告诉epoch和batchSize即可
        /// </summary>
        public static void TrainingLoop(Tensor x, Tensor y,
                                        Module<Tensor, Tensor> model,
                                        LossEnum lossFunction,
                                        OptimEnum optimizerType,
                                        double lr=1e-3,
                                        int epochs = 10,
                                        double goal = 0.0001,
                                        int batchSize = 32,
                                        double trainRatio = 0.8)
        { 
            var (trainLd, testLd, trainSize, testSize) =
                DataUtil.MakeLoaders(x, y, trainRatio, batchSize);

            var loss = LossFactory.Create(lossFunction);
            var opt = OptimFactory.Create(optimizerType, model, lr);

            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                Console.WriteLine($"\n--- Epoch {epoch}/{epochs} ---");

                Train(model, opt, loss, trainLd, epoch, batchSize, trainSize);

                if (Validation(x, y, model, loss, goal, epoch, lossFunction == LossEnum.CrossEntropy))
                {
                    break;
                }
            }
            Console.WriteLine("\nTraining complete.");
        }


        private static bool Validation(
            Tensor x,
            Tensor y,
            Module<Tensor, Tensor> model,
            Loss<Tensor, Tensor, Tensor> loss,
            double goal,
            int epoch,
            bool evaluatedAccuracy=false)
        {
            using (torch.no_grad())
            {      // 推理阶段不需要梯度

                model.eval();

                var prediction = model.forward(x);
                var output = loss.forward(prediction, y);
                var lossValue = output.ToSingle();                

                var sb = $"\rTrain: epoch {epoch} Loss: {lossValue.ToString("0.000000")}";
                if (evaluatedAccuracy)
                {
                    var accu = argmax(prediction, dim: 1);
                    float accuracy = accu.eq(y).to_type(ScalarType.Float32).mean().item<float>();
                    sb+=($", Accuracy: {accuracy:P2}");
                }

                Console.WriteLine(sb);

                if (lossValue <= goal)
                {
                    Console.WriteLine($"目标损失 {goal} 达成，提前结束训练。");
                    return true;
                }

                return false;
            }
        }
        private static void Train(
            Module<Tensor, Tensor> model,
            torch.optim.Optimizer opt,
            Loss<Tensor, Tensor, Tensor> loss,
            IEnumerable<(Tensor, Tensor)> dataLoader,
            int epoch,
            long batchSize,
            long size)
        {
            model.train();

            int batchId = 1;
            long total = 0;
            long correct = 0;

            foreach (var (data, target) in dataLoader)
            {

                 using (var d = torch.NewDisposeScope())
                {

                    var prediction = model.forward(data);
                    var output =  loss.forward(prediction, target);
                    opt.zero_grad();
                    output.backward();
                    opt.step();

                    total += target.shape[0];

                    correct += prediction.argmax(1).eq(target).sum().ToInt64();

                    batchId++;
                }
            }
        }
    }
}