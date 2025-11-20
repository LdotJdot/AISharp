using System;
using System.Linq;
using Tensorflow;
using Tensorflow.Keras.Callbacks;
using Tensorflow.Keras.Engine;
using Tensorflow.Keras.Engine.DataAdapters;
using Tensorflow.Keras.Layers;
using Tensorflow.Keras.Metrics;
using Tensorflow.Keras.Optimizers;
using Tensorflow.NumPy;
using static Tensorflow.Binding;
using static Tensorflow.KerasApi;

namespace ANNTensorflow.Tests
{
    public class Test_tensorflow
    {

        public static void Case1()
        {
            tf.set_random_seed(42);

            // 生成数据
            var x_data = np.random.randn(500, 2).astype(np.float32) * 10.0f;
            var y_data = np.sum(np.power(x_data, 2), axis: 1);
            y_data = np.expand_dims(y_data, 1);  // 保持维度 (2000, 1)


            // 构建模型
            var model = keras.Sequential();
            model.add(keras.layers.Dense(64, activation: "sigmoid"));
            model.add(keras.layers.Dense(32, activation: "relu"));
            model.add(keras.layers.Dropout(0.001f));
            model.add(keras.layers.Dense(1));  // 输出层

            // 编译模型
            model.compile(
                optimizer: keras.optimizers.Adam(2e-3f),
                loss: keras.losses.MeanSquaredError()
            );

            // 训练模型
            model.fit(
                x_data, y_data,
                batch_size: 100,        // 全部按平均更新，测试用
                epochs: 4000,
                verbose:0
            );

            // 推理预测
            var x_new = tf.constant(new float[,] { { 3.14f, 2.5f } });
            var tensorResult = model.predict(x_new);

            // 验证结果：3.14² + 2.5² + 5² = 9.8596 + 6.25 + 25 = 41.1096
            Console.WriteLine($"Predict: {tensorResult.numpy()[0,0]}");
            Console.WriteLine($"Expected: {3.14f* 3.14f+2.5*2.5}");
        }
     }
}
