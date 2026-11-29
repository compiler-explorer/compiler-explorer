// Use The main() Event GCC or Clang with:
// -std=c++26 -fthe-main-event -Wall -pedantic -Werror
// Select Lyra 1.8.0 in Libraries.

#include <lyra/lyra.hpp>
#include <algorithm>
#include <cstdio>
#include <map>
#include <optional>
#include <print>
#include <ranges>
#include <sstream>
#include <string>

using namespace std;

const map<string, string> meows {
 { "English", "meow" },
 { "French", "miaou" },
 { "German", "miau" }
};

struct arguments
{
 string language = "English";
 int count = 1;
 bool help = false;
 optional<string> error;
 lyra::cli parser;

 arguments()
 {
  parser |= lyra::help(help);
  parser |= lyra::opt(language, "language")
   ["-l"]["--language"]("Cat language")
   .choices("English", "French", "German");
  parser |= lyra::opt(count, "count")
   ["-n"]["--count"]("Number of meows")
   .choices([](int n) { return 1 <= n && n <= 5; });
 }

 void operator()(int argc, char **argv)
 {
  if(const auto result = parser.parse({ argc, argv }); !result)
   error = result.message();
 }
} args;

int main(args)
{
 if(args.error)
 {
  println(stderr, "Error: {}", *args.error);
  return 1;
 }

 if(args.help)
 {
  ostringstream text;

  text << args.parser;
  print("{}", text.str());
  return 0;
 }

 println("{} cat:", args.language);
 ranges::for_each(views::iota(0, args.count),
  [](int) { println("{}", meows.at(args.language)); });
}
