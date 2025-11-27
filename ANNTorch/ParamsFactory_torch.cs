using System.Reflection;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public enum LossEnum
{
    MSE,            // 回归
    MAE,
    CrossEntropy,   // 分类
    SmoothL1
}

internal static class LossFactory
{
    public static Loss<Tensor, Tensor, Tensor> Create(LossEnum e)
    {
        return e switch
        {
            LossEnum.MSE => torch.nn.MSELoss(),
            LossEnum.MAE => torch.nn.L1Loss(),
            LossEnum.CrossEntropy => torch.nn.CrossEntropyLoss(),
            LossEnum.SmoothL1 => torch.nn.SmoothL1Loss(),
            _ => throw new ArgumentException($"unknown loss {e}")
        };
    }
}

public enum OptimEnum
{
    SGD,
    Adam,
    AdamW,
    RMSprop
}

internal static class OptimFactory
{
    public static torch.optim.Optimizer Create(OptimEnum e, Module<Tensor, Tensor> model,double lr)
    {
        return e switch
        {
            OptimEnum.SGD => torch.optim.SGD(model.parameters(), lr),
            OptimEnum.Adam => torch.optim.Adam(model.parameters(), lr),
            OptimEnum.AdamW => torch.optim.AdamW(model.parameters(), lr),
            OptimEnum.RMSprop => torch.optim.RMSProp(model.parameters(), lr),
            _ => throw new ArgumentException($"unknown optim {e}")
        };
    }
}


public enum Activation
{
    Relu,
    Sigmoid,
    Tanh,
    Identity,
    Softmax,
    LogSoftmax
}

internal static class ActivationFactory
{
    public static Module<Tensor, Tensor> BuildActivation(Activation act)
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
}