using InteropDotNet;
using Tesseract;

namespace OCRSharp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            if (args == null || args.Length < 1 || !File.Exists(args[0]))
            {
                Console.WriteLine("打开的图片路径错误。请输入参数或拖入文件");
                Console.WriteLine("任意键退出...");
                Console.ReadKey();
                return;
            }


            // https://github.com/gumblex/tessdata_chi/releases

            string tessDataPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "tdata");


            string imgPath = args[0];
            
            try
            {


                // 1. 指定 Tesseract 数据路径（包含 tessdata 文件夹）
                // 2. 创建引擎实例（参数：语言包、数据路径）
                using (var engine = new TesseractEngine(tessDataPath, "chi_sim+ eng", EngineMode.LstmOnly))
                {                    
                    // 3. 加载图像
                     using (var img = Pix.LoadFromFile(imgPath))
                    {
                        Console.WriteLine("ready to run");
                        // 4. 创建页面对象
                        using (var page = engine.Process(img, PageSegMode.Auto))
                        {
                                                    
                            // 5. 获取识别结果
                            string text = page.GetText();
                            Console.WriteLine("识别结果：\n" + text.Replace(" ", ""));

                            Console.WriteLine("Text (iterator):");
                            using (var iter = page.GetIterator())
                            {
                                iter.Begin();

                                do
                                {
                                    do
                                    {
                                        do
                                        {
                                            do
                                            {
                                                if (iter.IsAtBeginningOf(PageIteratorLevel.TextLine))
                                                {
                                                    iter.GetImage(PageIteratorLevel.TextLine, 0,out var x,out var y);
                                                    Console.WriteLine($"<BLOCK> ({x},{y}): {iter.GetWordRecognitionLanguage()}");

                                                }

                                                Console.Write(iter.GetText(PageIteratorLevel.Word));
                                                Console.Write(" ");

                                                if (iter.IsAtFinalOf(PageIteratorLevel.TextLine, PageIteratorLevel.Word))
                                                {
                                                    Console.WriteLine();
                                                }
                                            } while (iter.Next(PageIteratorLevel.TextLine, PageIteratorLevel.Word));

                                            if (iter.IsAtFinalOf(PageIteratorLevel.Para, PageIteratorLevel.TextLine))
                                            {
                                                Console.WriteLine();
                                            }
                                        } while (iter.Next(PageIteratorLevel.Para, PageIteratorLevel.TextLine));
                                    } while (iter.Next(PageIteratorLevel.Block, PageIteratorLevel.Para));
                                } while (iter.Next(PageIteratorLevel.Block));
                            }




                            // 6. 获取置信度（可选）
                            float confidence = page.GetMeanConfidence();
                            Console.WriteLine($"平均置信度：{confidence:F2}");
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"错误：{ex.Message}");
                Console.WriteLine($"错误：{ex.StackTrace}");
                Console.WriteLine($"错误：{ex.InnerException?.Message}");
                Console.WriteLine($"错误：{ex.InnerException?.StackTrace}");
            }



            // 转pdf
            using (IResultRenderer renderer = Tesseract.PdfResultRenderer.CreatePdfRenderer(@"test.pdf", tessDataPath, false))
            {
                // PDF Title
                using (renderer.BeginDocument("Serachablepdftest"))
                {
                    using (TesseractEngine engine = new TesseractEngine(tessDataPath, "chi_sim+eng", EngineMode.Default))
                    {
                        using (var img = Pix.LoadFromFile(imgPath))
                        {
                            using (var page = engine.Process(img, "Serachablepdftest"))
                            {
                                renderer.AddPage(page);
                            }
                        }
                    }
                }
            }
            Console.WriteLine("任意键退出...");
            Console.ReadKey();
        }
    }
}
