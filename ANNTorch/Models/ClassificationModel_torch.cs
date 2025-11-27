using ANNTorch.Models.Common;
using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace ANNTorch.Models
{
    public class ClassificationModel_torch : Module<Tensor, Tensor>
    {
        const double epsillon = 1e-6;

        Module<Tensor, Tensor>? features = null;
        Module<Tensor, Tensor>? outputLayer = null;
        private readonly Activation _outputActivation;
        private readonly int _numClasses;

 
        public ClassificationModel_torch(string modelName, int inputSize, HiddenLayerInfo[] hiddenLayers, int numClasses, Activation outputActivation = Activation.Softmax)
            : base(modelName)
        {
            _numClasses = numClasses;
            _outputActivation = outputActivation;

            List<Module<Tensor, Tensor>> layers = new List<Module<Tensor, Tensor>>();

            // 构建隐藏层
            if (hiddenLayers.Length == 0)
            {
                // 如果没有隐藏层，直接连接输入到输出
                layers.Add(Linear(inputSize, numClasses));
            }
            else
            {
                int lastSize = inputSize;
                foreach (var layer in hiddenLayers)
                {
                    layers.Add(Linear(lastSize, layer.Size));
                    lastSize = layer.Size;
                    layers.Add(ActivationFactory.BuildActivation(layer.Activation));
                    if (layer.Dropout > epsillon)
                    {
                        layers.Add(Dropout(layer.Dropout));
                    }
                }
                // 添加输出层
                layers.Add(Linear(lastSize, numClasses));
            }

            features = Sequential(layers.ToArray());
            outputLayer = ActivationFactory.BuildActivation(outputActivation);
            RegisterComponents();
        }


        public override Tensor forward(Tensor input)
        {
            if (features == null || outputLayer == null)
                throw new InvalidOperationException("The model is not properly initialized.");

            Tensor hiddenOutput = features.forward(input);
            Tensor output = outputLayer.forward(hiddenOutput);
            return output;
        }

        /// <summary>
        /// 预测方法，返回每个类别的概率
        /// </summary>
        public Tensor PredictProbabilities(Tensor input)
        {
            using (no_grad())
            {
                eval();
                return forward(input);
            }
        }

        /// <summary>
        /// 预测方法，返回最可能的类别索引
        /// </summary>
        public Tensor PredictClasses(Tensor input)
        {
            Tensor probabilities = PredictProbabilities(input);
            return argmax(probabilities, dim: 1);
        }

        /// <summary>
        /// 预测方法，返回最可能的类别索引和对应的概率
        /// </summary>
        public (Tensor classes, Tensor probabilities) PredictWithConfidence(Tensor input)
        {
            Tensor probabilities = PredictProbabilities(input);
            Tensor classes = argmax(probabilities, dim: 1);
            Tensor maxProbabilities = max(probabilities, dim: 1).values;

            return (classes, maxProbabilities);
        }

        /// <summary>
        /// 计算预测的准确率
        /// </summary>
        public double CalculateAccuracy(Tensor input, Tensor trueLabels)
        {
            Tensor predictedClasses = PredictClasses(input);
            Tensor correct = eq(predictedClasses, trueLabels);

            double accuracy = correct.to_type(ScalarType.Float32).mean().item<float>();
            return accuracy;
        }
    }
}