using System;
using System.Diagnostics.CodeAnalysis;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace ANNTorch.Models
{
    public enum Activation
    {
        Relu,
        Sigmoid,
        Tanh,
        Identity,
        Softmax,
        LogSoftmax
    }

    public readonly struct HiddenLayerInfo
    {
        public readonly int Size;
        public readonly Activation Activation =Activation.Relu;
        public readonly double Dropout = 0;

        public HiddenLayerInfo(int size, Activation act = Activation.Relu, double dropout = 0)
        {
            Size= size;
            Activation= act;
            Dropout= dropout;
        }

        public static implicit operator HiddenLayerInfo((int,Activation) layer)
        {
            return new HiddenLayerInfo(layer.Item1,layer.Item2);
        }
    }



    public class SimpleFitting_torch : Module<Tensor, Tensor>
    {
        const double epsillon = 1e-6;

        Module<Tensor, Tensor>? features = null;

        public static void RegAOT
            <[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.NonPublicProperties)] T>
(T t)
        {
            t.GetType();
        }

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
                    layers.Add(BuildActivation(l.Activation));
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

        Module<Tensor, Tensor> BuildActivation(Activation act)
        {
            return act switch
            {
                Activation.Relu => ReLU(),
                Activation.Sigmoid => Sigmoid(),
                Activation.Tanh => Tanh(),
                Activation.Identity => Identity(),
                Activation.Softmax => Softmax(1),
                Activation.LogSoftmax => LogSoftmax(1),
                _ => throw new NotImplementedException(),
            };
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