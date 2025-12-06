using System.Diagnostics;
using System.Text;
using Whisper.net;

namespace speech
{

    internal class WhisperManager:IDisposable
    {
        WhisperFactory whisperFactory;
        WhisperProcessor processor;


        public WhisperManager(string path)
        {
            whisperFactory = WhisperFactory.FromPath(path);
            processor = whisperFactory.CreateBuilder()
               .WithLanguage("zh")
               .WithPrompt("以下是，简体中文普通话的句子。")
               .WithThreads(16)    
               .Build();            
        }
        
        public async Task<string> RunAsync(string path)
        {
            try
            {
                var sb = new StringBuilder();
                using var fileStream = File.OpenRead(path);
                
                await foreach (var seg in processor.ProcessAsync(fileStream))
                {
                    var str = $"{seg.Start}->{seg.End}: {seg.Text}\r\n";
                    sb.AppendLine(str);
                    var per = (fileStream.Position / fileStream.Length*100).ToString("N2");
                }
                return sb.ToString();
            }
            catch (Exception ex)
            {
                return ex.Message;
            }
        }

        public void Dispose()
        {
            processor.Dispose();
            whisperFactory.Dispose();
        }
    }
}

