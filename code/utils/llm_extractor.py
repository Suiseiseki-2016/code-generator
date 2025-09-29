from typing import Dict, Any
from code.utils.model_chat import model_chat


def call_openrouter_api(prompt: str, input_text: str) -> str:
    # 调用本地 model_chat 函数
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": input_text}
    ]
    return model_chat(messages)


def translator(content: str) -> str:
    prompt = """
    You need to translate the following content to English.
    """
    return call_openrouter_api(prompt, content)


def llm_extract(problem: str, solution: str) -> Dict[str, Any]:
    prompt = """
    Extract the core content from the solution for problem "{problem}".
    Return only the extracted content as plain text. Don't include any code or other problem's solution. (Every solution will start with problem-A or 1000A)
    If no content is found, return None.
    """
    input_text = f"""
    Problem: {problem}
    ----------------------
    Content:
    {solution}
    ----------------------
    """
    return call_openrouter_api(prompt, input_text)


def solution_extractor(problem: str, solution: str) -> str:
    llm_result = llm_extract(problem, solution)
    return translator(llm_result)


if __name__ == "__main__":
    problem = "1/A"
    solution = """
    Problem A. The constraint that edges of each flagstone much be parralel to edges of the square allows to analyze X and Y axes separately, that is, how many segments of length 'a' are needed to cover segment of length 'm' and 'n' -- and take product of these two quantities. Answer = ceil(m/a) * ceil(n/a), where ceil(x) is the least integer which is above or equal to x. Using integers only, it is usually written as ((m+a-1)/a)*((n+a-1)/a). Note that answer may be as large as 10^18, which does not fit in 32-bit integer. Most difficulties, if any, contestants had with data types and operator priority, which are highly dependant on language used, so they are not covered here. Problem B. Let each letter representation of column number be associated with integer in radix-26, where 'A' = 0, 'B' = 1 ... 'Z'=25. Then, when converting letter representation to decimal representation, we take associated integer and add one plus quantity of valid all letter representations which are shorter than letter representation being converted. When converting from decimal representation to letter representation, we have to decide how many letters do we need. Easiest way to do this is to subtract one from number, then quantity of letter representation having length 1, then 2, then 3, and so on, until next subtraction would have produced negative result. At that point, the reduced number is the one which must be written using defined association with fixed number  of digits, with leading zeroes (i.e. 'A's) as needed. Note that there is other ways to do the same which produce more compact code, but they are more error-prone as well. Problem C. The points can be vertices of regular N-polygon, if, and only if, for each pair, difference of their polar angles (as viewed from center of polygon) is a multiple of 2*pi/N. All points should lie on the circle with same center as the polygon. We can locate the center of polygon/circle [but we may avoid this, as a chord (like, say, (x1,y1)-(x2,y2)) is seen at twice greater angle from center, than it is seen from other point of a cricle (x3,y3)]. There are many ways to locate center of circle, the way I used is to build midpoint perpendiculares to segments (x1,y1)-(x2,y2) and (x2,y2)-(x3,y3) in form y = a*x + b and find their intersection. Formula y = a*x + b has drawback that it cannot be used if line is parallel to y, possible workaround is to rotate all points by random angle (using formulae x' = x*cos(a) - y*sin(a), y' = y*cos(a) + x*sin(a) ) until no segments are horizontal (and hence no perperdiculares are vertical). After the coordinates of the center are known, we use fancy function atan2, which returns angle in right quadrant: a[i] = atan2(y[i]-ycenter, x[i]-xcenter) Area of  regular polygon increases with increasing N, so it is possible just to iterate through all possible values on N in ascending order, and exit from cycle as first satisfying N is found. Using sin(x) is makes it easy: sin(x) = 0 when x is mutiple of pi. So, for points to belong to regular, N-polygon, sin( N * (a[i]-a[j]) /2 )=0 because of finite precision arithmetic,  fabs( sin( N * (a[i]-a[j]) /2 ) ) < epsn}
    """
    print(solution_extractor(problem, solution))
    solution = """
    Hello Codeforces!On Sunday, July 14, 2019 at 22:45UTC+8 Educational Codeforces Round 68 (Rated for Div. 2) will start.Series of Educational Rounds continue being held as Harbour.Space University initiative! You can read the details about the cooperation between Harbour.Space University and Codeforces in the blog post.This round will be rated for the participants with rating lower than 2100. It will be held on extended ICPC rules. The penalty for each incorrect submission until the submission with a full solution is 10 minutes. After the end of the contest you will have 12 hours to hack any solution you want. You will have access to copy any solution and test it locally.You will be given 7 problems and 2 hours to solve them.The problems were invented and prepared by Roman Roms Glazov, Adilbek adedalic Dalabaev, Vladimir vovuh Petrov, Ivan BledDest Androsov, Maksim Neon Mescheryakov and me. Also huge thanks to Mike MikeMirzayanov Mirzayanov for great systems Polygon and Codeforces.Good luck to all participants!Congratulations to the winners: Rank Competitor Problems Solved Penalty 1 Benq 7 347 2 Geothermal 6 120 3 tmwilliamlin168 6 168 4 neal 6 174 5 square1001 6 174 Congratulations to the best hackers: Rank Competitor Hack Count 1 algmyr 8:-4 2 Half-Blood_Prince 3:-1 3 El_Profesor_Aegon 2 4 plusplus6408 2 5 Benq 2:-1 47 successful hacks and 344 unsuccessful hacks were made in total!And finally people who were the first to solve each problem: Problem Competitor Penalty A dorijanlendvaj 0:01 B MesyuraTheOldDumbGoblin 0:04 C aneesh2312 0:04 D Benq 0:09 E Denisov 0:21 F Benq 0:15 G ecnerwala 1:07 UPD: Editorial is out
    """
    print(solution_extractor(problem, solution))