using LumConfg;
using NAudio.Wave;
using speech;
using System;
using System.IO;
using System.Threading;

namespace NaudioRec
{
    internal class Program
    {
        private static WaveInEvent? waveIn;
        private static WaveFileWriter? writer;
        private static readonly string OutFile = "d:\\record.wav";  //临时输出文件
        private static AutoResetEvent stop=new AutoResetEvent(false);
        private static LumConfigManager con = new LumConfigManager("model.conf");

        private static void Main()
        {
            var wm = new WhisperManager((string)con.Get("modelPath"));  //输入模型地址，model文件夹下面提供了一个tiny版模型可以直接用

            while (true)
            {
                bool started = false;
                Console.WriteLine("按 Space 开始/停止录音");

                while (true)
                {
                    var key = Console.ReadKey(true).Key;
                    if (key == ConsoleKey.Spacebar)
                    {
                        if (started)
                        {
                            StopRec();
                            break;
                        }
                        else
                        {
                            StartRec();
                        }
                        started=!started;
                    }
                }



                var res = wm.RunAsync(OutFile).GetAwaiter().GetResult();

                Console.WriteLine(res);             
            }
        }

        private static void StartRec()
        {            
            waveIn = new WaveInEvent
            {
                DeviceNumber = 0,                      // 默认麦克风
                WaveFormat = new WaveFormat(16000, 1), // 44.1kHz 单声道
                BufferMilliseconds = 100
            };

            writer = new WaveFileWriter(OutFile, waveIn.WaveFormat);

            // 数据到达事件
            waveIn.DataAvailable += (s, e) =>
            {
                writer.Write(e.Buffer, 0, e.BytesRecorded);
            };

            // 录音停止事件（负责释放 writer）
            waveIn.RecordingStopped += (s, e) =>
            {
                writer?.Dispose();
                writer = null;
                waveIn?.Dispose();
                waveIn = null;
                stop.Set();
            };

            waveIn.StartRecording();
            Console.WriteLine(">>> 正在录音……");
        }

        private static void StopRec()
        {
            Console.WriteLine("<<< 停止录音");
            waveIn?.StopRecording();   // 触发 RecordingStopped 事件

            stop.WaitOne();
        }
    }
}