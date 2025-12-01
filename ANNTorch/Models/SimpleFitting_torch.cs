using ANNTorch.Models.Common;
using System;
using System.Diagnostics.CodeAnalysis;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace ANNTorch.Models
{
    public class SimpleFitting_torch : Module<Tensor, Tensor>
    {
        const double epsillon = 1e-6;

        Module<Tensor, Tensor>? features = null;


        public SimpleFitting_torch(string modelName, int inputSize, HiddenLayerInfo[] hiddenLayers, int outputSize):base(modelName)
        {

            List<Module<Tensor, Tensor>> layers = new();
             if (hiddenLayers.Length == 0)
            {
                layers.Add(Linear(inputSize, outputSize));
            }
            else
            {
                int lastSize = inputSize;
                foreach (var l in hiddenLayers)
                {
                    layers.Add(Linear(lastSize, l.Size));
                    lastSize = l.Size;
                    layers.Add(ActivationFactory.BuildActivation(l.Activation));
                    if (l.Dropout > epsillon)
                    {
                        layers.Add(Dropout(l.Dropout));
                    }
                }
            }

             

            layers.Add(Linear(hiddenLayers[^1].Size, outputSize));

            features=Sequential(layers.ToArray());
            RegisterComponents();
        }

      

        public override Tensor forward(Tensor input)
        {
            if(features==null) throw new Exception("The model is not created. Please call Create() method first.");
            
            return features!.forward(input);
        }

        public Tensor pred(Tensor input)
        {
            // 3. 预测
            using (torch.no_grad())      // 推理阶段不需要梯度
            {
                features?.eval();
                Tensor y_pred = forward(input);
                return y_pred;   // 输出标量
            }
        }
    }
}