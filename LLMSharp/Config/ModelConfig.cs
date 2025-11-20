using System;

namespace LLMSharp
{
    /// <summary>
    /// Transformer语言模型的配置类
    /// 包含模型的所有超参数和架构设置
    /// </summary>
    public class ModelConfig
    {
        // ==================== 词汇和基础维度配置 ====================

        /// <summary>
        /// 词表大小
        /// </summary>
        public int VocabSize { get; set; } = 50257; // 通常使用GPT-2的词表大小

        /// <summary>
        /// 模型隐藏层维度（也是词向量维度）
        /// </summary>
        public int HiddenDim { get; set; } = 768;

        /// <summary>
        /// 最大序列长度
        /// </summary>
        public int MaxSequenceLength { get; set; } = 1024;

        // ==================== Transformer层配置 ====================

        /// <summary>
        /// Transformer层数
        /// </summary>
        public int NumLayers { get; set; } = 12;

        /// <summary>
        /// 注意力头数量
        /// </summary>
        public int NumHeads { get; set; } = 12;

        /// <summary>
        /// 每个注意力头的维度（通常为 HiddenDim / NumHeads）
        /// </summary>
        public int HeadDim => HiddenDim / NumHeads;

        // ==================== 前馈网络配置 ====================

        /// <summary>
        /// 前馈网络中间层维度（通常是HiddenDim的4倍）
        /// </summary>
        public int FeedForwardDim { get; set; } = 3072; // 768 * 4

        // ==================== 正则化配置 ====================

        /// <summary>
        /// Dropout比率
        /// </summary>
        public float DropoutRate { get; set; } = 0.1f;

        /// <summary>
        /// 注意力Dropout比率
        /// </summary>
        public float AttentionDropoutRate { get; set; } = 0.1f;

        /// <summary>
        /// 层归一化的epsilon值
        /// </summary>
        public float LayerNormEps { get; set; } = 1e-5f;

        // ==================== 激活函数配置 ====================

        /// <summary>
        /// 前馈网络中使用的激活函数
        /// </summary>
        public ActivationType Activation { get; set; } = ActivationType.GELU;

        // ==================== 初始化配置 ====================

        /// <summary>
        /// 权重初始化范围
        /// </summary>
        public float InitRange { get; set; } = 0.02f;

        // ==================== 构造函数 ====================

        /// <summary>
        /// 默认构造函数
        /// </summary>
        public ModelConfig() { }

        /// <summary>
        /// 使用主要参数的构造函数
        /// </summary>
        public ModelConfig(int vocabSize, int hiddenDim, int numLayers, int numHeads, int maxSeqLen = 1024)
        {
            VocabSize = vocabSize;
            HiddenDim = hiddenDim;
            NumLayers = numLayers;
            NumHeads = numHeads;
            MaxSequenceLength = maxSeqLen;
            FeedForwardDim = 4 * hiddenDim; // 自动设置前馈网络维度
        }

        // ==================== 预定义配置 ====================

        /// <summary>
        /// 小型配置（用于测试和调试）
        /// </summary>
        public static ModelConfig TinyConfig()
        {
            return new ModelConfig
            {
                VocabSize = 1000,
                HiddenDim = 128,
                NumLayers = 4,
                NumHeads = 4,
                MaxSequenceLength = 256,
                FeedForwardDim = 512,
                DropoutRate = 0.1f,
                AttentionDropoutRate = 0.1f
            };
        }

        /// <summary>
        /// 小型配置（类似GPT-2 Small但缩小版）
        /// </summary>
        public static ModelConfig SmallConfig()
        {
            return new ModelConfig
            {
                VocabSize = 50257,
                HiddenDim = 768,
                NumLayers = 12,
                NumHeads = 12,
                MaxSequenceLength = 1024,
                FeedForwardDim = 3072,
                DropoutRate = 0.1f,
                AttentionDropoutRate = 0.1f
            };
        }

        /// <summary>
        /// 中等配置
        /// </summary>
        public static ModelConfig MediumConfig()
        {
            return new ModelConfig
            {
                VocabSize = 50257,
                HiddenDim = 1024,
                NumLayers = 24,
                NumHeads = 16,
                MaxSequenceLength = 1024,
                FeedForwardDim = 4096,
                DropoutRate = 0.1f,
                AttentionDropoutRate = 0.1f
            };
        }

        // ==================== 验证方法 ====================

        /// <summary>
        /// 验证配置的合理性
        /// </summary>
        public void Validate()
        {
            if (HiddenDim % NumHeads != 0)
            {
                throw new ArgumentException($"HiddenDim({HiddenDim}) must be divisible by NumHeads({NumHeads})");
            }

            if (VocabSize <= 0)
            {
                throw new ArgumentException($"VocabSize({VocabSize}) must be positive");
            }

            if (NumHeads <= 0)
            {
                throw new ArgumentException($"NumHeads({NumHeads}) must be positive");
            }

            if (HeadDim <= 0)
            {
                throw new ArgumentException($"HeadDim({HeadDim}) must be positive");
            }
        }

        /// <summary>
        /// 输出配置信息
        /// </summary>
        public override string ToString()
        {
            return $@"Transformer Model Configuration:
- VocabSize: {VocabSize}
- HiddenDim: {HiddenDim}
- NumLayers: {NumLayers}
- NumHeads: {NumHeads}
- HeadDim: {HeadDim}
- FeedForwardDim: {FeedForwardDim}
- MaxSequenceLength: {MaxSequenceLength}
- DropoutRate: {DropoutRate}
- AttentionDropoutRate: {AttentionDropoutRate}
- Activation: {Activation}";
        }
    }

    /// <summary>
    /// 激活函数类型枚举
    /// </summary>
    public enum ActivationType
    {
        GELU,
        ReLU,
        SiLU,
        Tanh
    }
}