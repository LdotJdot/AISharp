using System;
using System.Collections.Generic;
using System.Text;

namespace ANNTorch.Models.Common
{
    public readonly struct HiddenLayerInfo
    {
        public readonly int Size;
        public readonly Activation Activation = Activation.Relu;
        public readonly double Dropout = 0;

        public HiddenLayerInfo(int size, Activation act = Activation.Relu, double dropout = 0)
        {
            Size = size;
            Activation = act;
            Dropout = dropout;
        }

        public static implicit operator HiddenLayerInfo((int, Activation) layer)
        {
            return new HiddenLayerInfo(layer.Item1, layer.Item2);
        }
    }

}
