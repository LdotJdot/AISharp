// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2025 Niklas Swärd
// https://github.com/NickSwardh/YoloDotNet

using PoseEstimationDemo;
using SkiaSharp;
using System.Diagnostics;
using System.Globalization;
using YoloDotNet;
using YoloDotNet.Core;
using YoloDotNet.Enums;
using YoloDotNet.Extensions;
using YoloDotNet.Models;


namespace YoloDemo
{  
    internal class Program
    {


        static void Main(string[] args)
        {
            PoseCheck.Run(args);
            //ObjectDetect.Run();
        }
    }
}
