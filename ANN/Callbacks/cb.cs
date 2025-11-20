using Tensorflow;
using Tensorflow.Keras.Engine;

public class TargetReachedCallback : ICallback
{
    private readonly float? _targetAccuracy;
    private readonly float? _targetLoss;
    private bool _targetReached = false;
    private readonly bool _verbose;
    private IModel _model;

    public TargetReachedCallback(IModel model, float? targetAccuracy, float? targetLoss, bool verbose = false)
    {
        this._model = model;
        _targetAccuracy = targetAccuracy;
        _targetLoss = targetLoss;
        _verbose = verbose;
    }

    public void on_train_begin()
    {
        // 训练开始时的初始化
        _targetReached = false;
        if (_verbose)
        {
            if (_targetAccuracy.HasValue)
                Console.WriteLine($"训练开始，目标准确率: {_targetAccuracy.Value}");
            if (_targetLoss.HasValue)
                Console.WriteLine($"训练开始，目标损失: {_targetLoss.Value}");
        }
    }

    public void on_train_end()
    {
        if (_verbose)
        {
            if (_targetReached)
                Console.WriteLine("训练结束：已达到目标值");
            else
                Console.WriteLine("训练结束：未达到目标值");
        }
    }

    public void on_epoch_begin(int epoch)
    {
        // 每个epoch开始前不需要特殊处理
    }

    public void on_epoch_end(int epoch, Dictionary<string, float> epoch_logs)
    {
        if (_targetReached || _model == null) return;

        // 检查准确率目标
            if (_targetAccuracy.HasValue)
        {
            // 优先检查验证准确率
            if (epoch_logs.ContainsKey("val_accuracy") && epoch_logs["val_accuracy"] >= _targetAccuracy.Value)
            {
                if (_verbose)
                    Console.WriteLine($"Epoch {epoch}: 目标准确率 {_targetAccuracy.Value} 已达到 (当前: {epoch_logs["val_accuracy"]:F4})，停止训练");
                _model.Stop_training = true;
                _targetReached = true;
                return;
            }
            // 其次检查训练准确率
            else if (epoch_logs.ContainsKey("accuracy") && epoch_logs["accuracy"] >= _targetAccuracy.Value)
            {
                if (_verbose)
                    Console.WriteLine($"Epoch {epoch}: 目标准确率 {_targetAccuracy.Value} 已达到 (当前: {epoch_logs["accuracy"]:F4})，停止训练");
                _model.Stop_training = true;
                _targetReached = true;
                return;
            }
        }

        // 检查损失目标
        if (_targetLoss.HasValue)
        {
            // 优先检查验证损失
            if (epoch_logs.ContainsKey("val_loss") && epoch_logs["val_loss"] <= _targetLoss.Value)
            {
                if (_verbose)
                    Console.WriteLine($"Epoch {epoch}: 目标损失 {_targetLoss.Value} 已达到 (当前: {epoch_logs["val_loss"]:F4})，停止训练");
                _model.Stop_training = true;
                _targetReached = true;
                return;
            }
            // 其次检查训练损失
            else if (epoch_logs.ContainsKey("loss") && epoch_logs["loss"] <= _targetLoss.Value)
            {
                if (_verbose)
                    Console.WriteLine($"Epoch {epoch}: 目标损失 {_targetLoss.Value} 已达到 (当前: {epoch_logs["loss"]:F4})，停止训练");
                _model.Stop_training = true;
                _targetReached = true;
                return;
            }
        }

        // 每10个epoch输出一次进度（可选）
        if (_verbose && epoch % 10 == 0)
        {
            var progressInfo = new List<string>();

            if (_targetAccuracy.HasValue)
            {
                if (epoch_logs.ContainsKey("val_accuracy"))
                    progressInfo.Add($"val_accuracy: {epoch_logs["val_accuracy"]:F4}/{_targetAccuracy.Value}");
                else if (epoch_logs.ContainsKey("accuracy"))
                    progressInfo.Add($"accuracy: {epoch_logs["accuracy"]:F4}/{_targetAccuracy.Value}");
            }

            if (_targetLoss.HasValue)
            {
                if (epoch_logs.ContainsKey("val_loss"))
                    progressInfo.Add($"val_loss: {epoch_logs["val_loss"]:F4}/{_targetLoss.Value}");
                else if (epoch_logs.ContainsKey("loss"))
                    progressInfo.Add($"loss: {epoch_logs["loss"]:F4}/{_targetLoss.Value}");
            }

            if (progressInfo.Any())
                Console.WriteLine($"Epoch {epoch} 进度: {string.Join(", ", progressInfo)}");
        }
    }

    public void on_train_batch_begin(long step)
    {
        // 不需要实现
    }

    public void on_train_batch_end(long end_step, Dictionary<string, float> logs)
    {
        // 不需要实现
    }

    public void on_predict_begin()
    {
        // 不需要实现
    }

    public void on_predict_end()
    {
        // 不需要实现
    }

    public void on_predict_batch_begin(long step)
    {
        // 不需要实现
    }

    public void on_predict_batch_end(long end_step, Dictionary<string, Tensors> logs)
    {
        // 不需要实现
    }

    public void on_test_begin()
    {
        // 不需要实现
    }

    public void on_test_end(Dictionary<string, float> logs)
    {
        // 不需要实现
    }

    public void on_test_batch_begin(long step)
    {
        // 不需要实现
    }

    public void on_test_batch_end(long end_step, Dictionary<string, float> logs)
    {
        // 不需要实现
    }

    // 设置模型引用（重要！）
    public void SetModel(Model model)
    {
        _model = model;
    }

    public Dictionary<string, List<float>> history
    {
        get;
        set;
    }
}