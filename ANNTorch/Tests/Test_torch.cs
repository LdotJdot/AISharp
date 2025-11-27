using System;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;


namespace ANNTorch.Tests
{
    public class Test_torch
    {

        public static void Case1()
        {
            Tensor x = torch.randn(500, 2).multiply(10);
            Tensor y = x.pow(2).sum(1, true);  // 形状 (2000, 1)

            var model = Sequential(
                Linear(2, 64),
                Sigmoid(),
                Linear(64, 32),
                ReLU(),
                Dropout(0.001),
                Linear(32, 1)
            );

            var opt = torch.optim.Adam(model.parameters(), lr: 5e-3);
            var loss = torch.nn.functional.cross_entropy;
            model.train();
            for (int i = 0; i < 4000; i++)
            {

                var pred = model.forward(x);
                var l = loss(pred, y);

                opt.zero_grad();
                l.backward();
                opt.step();

                Console.WriteLine($"Step {i}: loss = {l.ToSingle():F4}");
            }


            using Tensor x_new = torch.tensor(new float[] { 3.14f, 2.5f }, new long[] { 1, 2 });
            
            using (torch.no_grad())      // 推理阶段不需要梯度
            {

                Tensor y_pred = model.forward(x_new);
                Console.WriteLine($"Predict: {y_pred.item<float>()}");
            }
            Console.WriteLine($"Expected: {3.14*3.14+2.5*2.5}");

        }
    }
}
